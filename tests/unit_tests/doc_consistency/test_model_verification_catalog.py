# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
import fnmatch
import html
import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
GENERATOR_PATH = REPO_ROOT / "scripts/docs/generate_model_verification_catalog.py"
RECIPE_METADATA_PATH = REPO_ROOT / "scripts/training/recipe_metadata.py"
# Items whose commands intentionally launch benchmark recipes.
BENCHMARK_ITEMS = frozenset(
    {"pretrain_performance", "pretrain_performance_hsdp", "pretrain_fsdp", "pretrain_weak_scaling"}
)


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("model_verification_catalog", GENERATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {GENERATOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generator() -> ModuleType:
    return _load_generator()


@pytest.fixture(scope="module")
def catalog(generator: ModuleType) -> dict[str, object]:
    return generator.build_catalog(REPO_ROOT)


def _models(catalog: dict[str, object]) -> dict[str, dict[str, object]]:
    return {model["slug"]: model for model in catalog["models"]}


def test_catalog_discovers_every_card_without_a_model_list(catalog: dict[str, object]) -> None:
    cards = sorted(REPO_ROOT.glob("examples/model_verification_cards/*/card.yaml"))
    models = _models(catalog)

    assert catalog["schema_version"] == 1
    assert set(models) == {card.parent.name for card in cards}
    assert {model["source_card"] for model in models.values()} == {
        card.relative_to(REPO_ROOT).as_posix() for card in cards
    }


@pytest.mark.parametrize(
    ("slug", "command_fragment"),
    [
        ("bagel", "bagel_7b_pretrain_32gpu_h100_bf16_config"),
        (
            "glm5-2",
            "glm52_pretrain_192gpu_gb200_bf16_config",
        ),
        (
            "qwen3.8-27b",
            "qwen35_vl_27b_pretrain_16gpu_gb200_bf16_mock_config",
        ),
    ],
)
def test_pilot_models_render_end_to_end(
    generator: ModuleType,
    catalog: dict[str, object],
    slug: str,
    command_fragment: str,
) -> None:
    model = _models(catalog)[slug]
    page = generator.render_model_section([model])

    assert f'id="verified-{slug}"' in page
    assert command_fragment in page
    assert 'class="verification-model-explorer"' in page
    assert "Exact command" in page
    assert "Expected result" in page
    assert "Full verification records" not in page


def test_current_heterogeneous_shapes_are_concrete_entries(catalog: dict[str, object]) -> None:
    models = _models(catalog)
    fsdp_entries = [
        entry for entry in models["nemotron-3.5-lightning"]["entries"] if entry["workflow"] == "pretrain_fsdp"
    ]
    weak_scaling_entries = [
        entry for entry in models["qwen3-30b-a3b"]["entries"] if entry["workflow"] == "pretrain_weak_scaling"
    ]

    assert {(entry["hardware"], entry["variant"], entry["precision"]) for entry in fsdp_entries} == {
        ("GB200", "bf16", "bf16"),
        ("GB200", "fp8_mx", "fp8_mx"),
    }
    assert [entry["dimensions"]["num_gpus"] for entry in weak_scaling_entries] == [8, 32, 128, 256]
    assert all(len(entry["commands"]) == 1 for entry in weak_scaling_entries)


def test_normalizer_never_generates_a_cartesian_product(generator: ModuleType, tmp_path: Path) -> None:
    card_path = tmp_path / "examples/model_verification_cards/fixture/card.yaml"
    card_path.parent.mkdir(parents=True)
    card_path.write_text(
        """\
title: fixture
summary: Exact-pair fixture.
verification_index: {}
model:
  hf_id: example/fixture
  hf_revision: deadbeef
  architecture: FixtureForCausalLM
  min_transformers_version: '1.0'
verification_environment:
  base_container: example:latest
  bridge_commit: cafe0000
items:
  pretrain:
    H100:
      status: verified
      precision: bf16
      command: run --nodes 1 --gpus-per-node 8 --precision bf16
      last_verified: 2026-08-24
      metrics: {loss: 1.0}
      expected_result: H100 BF16 succeeds.
    GB200:
      status: unverified
      precision: fp8_mx
      command: run --nodes 2 --gpus-per-node 4 --precision fp8_mx
      expected_result: GB200 FP8 is pending.
  export:
    all:
      status: unsupported
      expected_result: Export is unsupported.
  score:
    all:
      status: not_applicable
      expected_result: Scoring does not apply.
""",
        encoding="utf-8",
    )

    fixture = generator.build_catalog(tmp_path)
    entries = fixture["models"][0]["entries"]
    combinations = {(entry["workflow"], entry["hardware"], entry["precision"]) for entry in entries}

    assert combinations == {
        ("pretrain", "H100", "bf16"),
        ("pretrain", "GB200", "fp8_mx"),
        ("export", "all", None),
        ("score", "all", None),
    }
    assert ("pretrain", "H100", "fp8_mx") not in combinations
    assert ("pretrain", "GB200", "bf16") not in combinations
    assert {entry["status"] for entry in entries} == {
        "verified",
        "unverified",
        "unsupported",
        "not_applicable",
    }
    assert len({entry["source_pointer"] for entry in entries}) == len(entries)


def test_catalog_is_a_simple_model_directory(generator: ModuleType, catalog: dict[str, object]) -> None:
    page = generator.render_supported_models_page(catalog, REPO_ROOT, fern=False)

    assert page.count('class="verification-model-link"') == len(catalog["models"])
    assert "never combined into synthetic commands" in page
    assert 'href="deepseek/deepseek-v3.html#verified-deepseek-v3"' in page
    assert "NVIDIA-Nemotron-3-Super-120B-A12B-BF16</strong> <!-- pragma: allowlist secret -->" in page
    assert "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16</strong> <!-- pragma: allowlist secret -->" in page
    assert "# Supported Models" in page
    assert "data-model-explorer" not in page
    assert "verification-catalog-filters" not in page


def test_sphinx_model_page_renders_focused_combinations(generator: ModuleType, catalog: dict[str, object]) -> None:
    model = _models(catalog)["qwen3-30b-a3b"]
    page = generator.render_model_section([model])
    capability_workflows = {
        "import-export": {
            "hf_to_megatron_cpu",
            "hf_to_megatron_gpu",
            "megatron_to_hf_cpu",
            "megatron_to_hf_gpu",
        },
        "pretrain": {"pretrain", "pretrain_fsdp", "pretrain_weak_scaling"},
        "benchmark": {"pretrain_performance", "pretrain_performance_hsdp"},
        "sft": {"sft"},
        "lora": {"peft"},
        "long-context": {"sft_long_context"},
    }
    expected_entries = [
        entry for entry in model["entries"] if entry["workflow"] in set().union(*capability_workflows.values())
    ]

    assert page.count('data-capability-tab="') == len(capability_workflows)
    assert page.count('class="verification-combination"') == len(expected_entries)
    assert page.count('class="verification-model-detail"') == len(expected_entries)
    assert page.count('class="verification-filter-row"') == 1
    assert model["summary"] not in page
    assert "source card" not in page
    assert "Verification:" not in page
    assert f"### {model['hf_id']}" not in page
    assert set(workflow for _, _, workflows in generator.CAPABILITY_TABS for workflow in workflows) == set().union(
        *capability_workflows.values()
    )
    for precision in ("bf16", "fp8_mx", "nvfp4"):
        assert f'data-precision="{precision}"' in page
    hardware_values = {
        str(entry["hardware"]) for entry in expected_entries if entry.get("hardware") not in (None, "all")
    }
    for hardware in hardware_values:
        assert f'<button type="button" data-hardware="{hardware}">{hardware}</button>' in page
    for entry in expected_entries:
        assert page.count(f'id="{entry["entry_id"]}"') == 1
        assert f'data-entry="{entry["entry_id"]}"' in page
        if entry["workflow"] == "pretrain_performance":
            button = next(line for line in page.splitlines() if f'data-entry="{entry["entry_id"]}"' in line)
            assert 'data-capability="benchmark"' in button
        expected_hardware = "" if entry.get("hardware") in (None, "all") else entry["hardware"]
        button = next(line for line in page.splitlines() if f'data-entry="{entry["entry_id"]}"' in line)
        assert f'data-hardware="{expected_hardware}"' in button
        for command in entry["commands"]:
            assert html.escape(command) in page
        expected = entry["expected_result"]
        if entry["hardware"] == "GB300" and entry["workflow"] == "pretrain_performance":
            # Only the repeated performance figures in this result should change.
            expected = expected.replace(
                "the final ten steps average 5854.910 ms, 1030.070 TFLOP/s/GPU, and 44773.361 tokens/s/GPU",
                "the final ten steps were measured",
            )
        assert html.escape(expected) in page


@pytest.mark.parametrize("fern", [False, True])
def test_hsdp_performance_renders_as_a_separate_benchmark(
    generator: ModuleType, catalog: dict[str, object], fern: bool
) -> None:
    model = _models(catalog)["deepseek-v3"]
    page = generator.render_model_section([model], fern=fern)
    benchmark_entries = [
        entry
        for entry in model["entries"]
        if entry["workflow"] in {"pretrain_performance", "pretrain_performance_hsdp"}
    ]

    assert {entry["workflow"] for entry in benchmark_entries} == {"pretrain_performance", "pretrain_performance_hsdp"}
    assert "Benchmark · HSDP · GB300" in page
    for entry in benchmark_entries:
        assert page.count(f'id="{entry["entry_id"]}"') == 1
        button = next(line for line in page.splitlines() if f'data-entry="{entry["entry_id"]}"' in line)
        assert 'data-capability="benchmark"' in button
        for command in entry["commands"]:
            assert html.escape(command) in page


def test_full_verification_records_are_removed_from_every_model_page(
    generator: ModuleType, catalog: dict[str, object]
) -> None:
    for model in catalog["models"]:
        page = generator.render_model_section([model])
        assert "Full verification records" not in page
        assert 'class="verification-model-explorer"' in page


def test_recorded_training_metrics_are_rendered(generator: ModuleType, catalog: dict[str, object]) -> None:
    model = _models(catalog)["gpt-oss-120b"]
    page = generator.render_model_section([model])

    assert "Recorded metrics" in page
    assert 'class="verification-metric-list"' in page
    assert "verification-metric-grid" not in page
    assert "Initial loss" in page
    assert "Final loss" in page
    assert "Step time · last 10 avg" in page
    assert "4,995.630 ms" in page
    assert "Model throughput · last 10 avg" in page
    assert "535.230 TFLOP/s/GPU" in page
    assert "Token throughput · last 10 avg" in page
    assert "16,398.332 tokens/s/GPU" in page


@pytest.mark.unit
@pytest.mark.parametrize(
    ("hardware", "throughput", "visible"),
    [
        ("H100", 79.999, False),
        ("H100", 80, False),
        ("H100", 80.001, True),
        ("GB200", 399.999, False),
        ("GB200", 400, False),
        ("GB200", 400.001, True),
        ("H200", 900, False),
        ("GB300", 900, False),
        (None, 900, False),
        ("H100", None, False),
        ("H100", "900", False),
        ("GB200", "unavailable", False),
        ("GB200", float("nan"), False),
        ("GB200", float("inf"), False),
    ],
)
def test_performance_visibility_depends_on_model_throughput(
    generator: ModuleType, hardware: str | None, throughput: object, visible: bool
) -> None:
    entry = {
        "entry_id": "sample",
        "workflow": "sft",
        "hardware": hardware,
        "status": "verified",
        "commands": ["train"],
        "metrics": {
            "initial_loss": 1.5,
            "final_loss": 0.0,
            "peak_reserved_memory_gib": 42.0,
            "last_10_steps_step_time_ms_avg": 10.5,
            "last_10_steps_model_tflops_per_gpu_avg": throughput,
            "last_10_steps_tokens_per_second_per_gpu_avg": 9999.0,
        },
    }
    detail = "\n".join(generator._model_combination_detail(entry, heading_level=4))
    for text in (
        "Step time",
        "Model throughput",
        "Token throughput",
        "10.500 ms",
        "TFLOP/s/GPU",
        "9,999.000 tokens/s/GPU",
    ):
        assert (text in detail) == visible
    assert "<dd>1.5</dd>" in detail and "<dd>0</dd>" in detail and "42.000 GiB" in detail


@pytest.mark.unit
@pytest.mark.parametrize("fern", [False, True])
def test_missing_metrics_do_not_produce_placeholders(
    generator: ModuleType, catalog: dict[str, object], fern: bool
) -> None:
    model = _models(catalog)["gemma-4-26b-a4b-it"]
    entry = next(item.copy() for item in model["entries"] if item["workflow"] == "sft")
    for metrics in (None, {}, {"initial_loss": None, "last_10_steps_step_time_ms_avg": 90}):
        entry["metrics"] = metrics
        detail = "\n".join(generator._model_combination_detail(entry, heading_level=4, fern=fern))
        assert "Recorded metrics" not in detail
    entry["metrics"] = {"last_10_steps_model_tflops_per_gpu_avg": 90, "last_10_steps_step_time_ms_avg": None}
    detail = "\n".join(generator._model_combination_detail(entry, heading_level=4, fern=fern))
    assert "90 TFLOP/s/GPU" in detail
    assert "Step time" not in detail and "Token throughput" not in detail and "None ms" not in detail


@pytest.mark.unit
@pytest.mark.parametrize("fern", [False, True])
def test_supplementary_observations_keep_loss_without_performance(
    generator: ModuleType, catalog: dict[str, object], fern: bool
) -> None:
    model = _models(catalog)["qwen3.6-35b-a3b"]
    page = html.unescape(generator.render_model_section([model], fern=fern))
    assert 'Qwen3.5 observed metrics: {"final_loss": 0.9914345, "initial_loss": 2.151638}.' in page


@pytest.mark.unit
@pytest.mark.parametrize("fern", [False, True])
def test_performance_is_filtered_in_each_rendered_combination(
    generator: ModuleType, catalog: dict[str, object], fern: bool
) -> None:
    for model in catalog["models"]:
        page = generator.render_model_section([model], fern=fern)
        entries = {entry["entry_id"]: entry for entry in model["entries"]}
        details = re.findall(r'data-entry-detail="([^"]+)"(.*?)</article>', page, re.DOTALL)
        assert details
        for entry_id, detail in details:
            entry = entries[entry_id]
            metrics = entry["metrics"] or {}
            rate = metrics.get("last_10_steps_model_tflops_per_gpu_avg")
            threshold = {"H100": 80, "GB200": 400}.get(entry["hardware"])
            visible = threshold is not None and isinstance(rate, (int, float)) and threshold < rate < float("inf")
            for key, label in (
                ("last_10_steps_step_time_ms_avg", "Step time"),
                ("last_10_steps_model_tflops_per_gpu_avg", "Model throughput"),
                ("last_10_steps_tokens_per_second_per_gpu_avg", "Token throughput"),
            ):
                assert (f"<dt>{label} · last 10 avg</dt>" in detail) == (visible and metrics.get(key) is not None), (
                    entry_id
                )
            if not visible:
                result = detail.split('class="verification-expected-result"')[1]
                assert not any(key in result for key in generator.PERFORMANCE_METRICS), entry_id
                assert not re.search(r"\d (?:ms\b|(?:model )?TFLOP/s/GPU|(?:tokens|token slots)/)", result), entry_id
            assert "<dd>None" not in detail, entry_id


def test_models_map_to_canonical_guides(generator: ModuleType, catalog: dict[str, object]) -> None:
    models = _models(catalog)
    paths = {slug: generator._find_model_doc(REPO_ROOT, model) for slug, model in models.items()}

    assert all(path != "models/README.md" for path in paths.values())
    assert len(set(paths.values())) == len(models)
    assert paths["gpt-oss-20b"] == "models/gpt_oss/gpt-oss-20b.md"
    assert paths["gpt-oss-120b"] == "models/gpt_oss/gpt-oss-120b.md"
    assert paths["muse-glimmer-30b"] == "models/muse_glimmer/muse-glimmer.md"
    assert paths["nemotron-3-nano-4b"] == "models/nemotron/nemotron3-nano-4b.md"
    assert paths["nemotron-3-super-120b-a12b"] == "models/nemotron/nemotron3-super.md"
    assert paths["nemotron-3.5-super-vl-120b-a12b"] == "models/nemotron/nemotron3.5-super-vl.md"
    assert paths["nemotron-3.5-super-vl-120b-a12b-text-only"] == "models/nemotron/nemotron3.5-super-vl-text-only.md"
    assert paths["nemotron-3-ultra-550b-a55b"] == "models/nemotron/nemotron3-ultra.md"
    assert paths["qwen3.8-27b"] == "models/qwen/qwen3.8-27b.md"


def test_model_page_merge_preserves_intro_and_replaces_old_sections(generator: ModuleType) -> None:
    original = "# Example\n\nHandwritten summary.\n\n## Architecture\n\nDetails.\n"
    section = f"{generator.MODEL_SECTION_START}\n\n## Verified configurations\n\n{generator.MODEL_SECTION_END}\n"
    merged = generator._merge_model_page(original, section)

    assert merged.startswith("# Example\n\nHandwritten summary.\n\n" + generator.MODEL_SECTION_START)
    assert "## Architecture" not in merged
    assert "Details." not in merged
    assert generator._merge_model_page(merged, section) == merged
    assert generator._merge_model_page(original, section, title="New title").startswith("# New title\n\n")


@pytest.mark.parametrize("guide", ["nemotron3.5-super-vl", "nemotron3.5-super-vl-text-only"])
def test_released_nemotron_guides_are_published(generator: ModuleType, catalog: dict[str, object], guide: str) -> None:
    index = (REPO_ROOT / "docs/models/nemotron/index.md").read_text(encoding="utf-8")
    fern_index = (REPO_ROOT / "docs/fern/versions/nightly/pages/models/nemotron/index.mdx").read_text(encoding="utf-8")
    nav = (REPO_ROOT / "docs/fern/versions/nightly.yml").read_text(encoding="utf-8")

    assert f"\n{guide}.md\n" in index
    assert f"]({guide}.md)" in index
    assert f"]({guide}.md)" in fern_index
    assert f"path: ./nightly/pages/models/nemotron/{guide}.mdx" in nav
    assert (REPO_ROOT / f"docs/models/nemotron/{guide}.md").is_file()
    assert (REPO_ROOT / f"docs/fern/versions/nightly/pages/models/nemotron/{guide}.mdx").is_file()
    for fern in (False, True):
        page = generator.render_supported_models_page(catalog, REPO_ROOT, fern=fern)
        suffix = "" if fern else ".html"
        assert f'href="nemotron/{guide}{suffix}#' in page
        assert f"**{len(catalog['models'])} model cards**" in page

    config = ast.parse((REPO_ROOT / "docs/conf.py").read_text(encoding="utf-8"))
    excludes = next(
        ast.literal_eval(node.value)
        for node in config.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "exclude_patterns" for target in node.targets)
    )
    assert not any(fnmatch.fnmatch(f"models/nemotron/{guide}.md", pattern) for pattern in excludes)

    fern_config = yaml.safe_load((REPO_ROOT / "docs/fern/docs.yml").read_text(encoding="utf-8"))
    slug = "nemotron-3-5-super-text-only" if guide.endswith("text-only") else "nemotron-3-5-super-vl"
    for redirect in fern_config.get("redirects", []):
        assert not redirect["source"].endswith(f"/supported-models/nemotron/{slug}")
        assert not redirect["source"].endswith(f"/models/nemotron/{guide}.html")


def test_generated_outputs_and_navigation_are_current(generator: ModuleType, catalog: dict[str, object]) -> None:
    nav = (REPO_ROOT / "docs/fern/versions/nightly.yml").read_text(encoding="utf-8")
    supported_models = (REPO_ROOT / "docs/models/README.md").read_text(encoding="utf-8")

    assert generator.generate(REPO_ROOT, check=True)
    for model in catalog["models"]:
        model_doc = generator._find_model_doc(REPO_ROOT, model)
        page = (REPO_ROOT / "docs" / model_doc).read_text(encoding="utf-8")
        assert f'id="verified-{model["slug"]}"' in page
        assert page.count(generator.MODEL_SECTION_START) == 1
        assert model["summary"] not in page
        assert f"model-verification/models/{model['slug']}.mdx" not in nav
    deepseek_page = (REPO_ROOT / "docs/models/deepseek/deepseek-v3.md").read_text(encoding="utf-8")
    assert "is a large-scale Mixture-of-Experts" in deepseek_page
    assert "## Conversion with" not in deepseek_page
    assert "pretrain_performance.H100" not in deepseek_page
    assert 'href="deepseek/deepseek-v3.html#verified-deepseek-v3"' in supported_models
    assert 'href="gpt_oss/gpt-oss-20b.html#verified-gpt-oss-20b"' in supported_models
    assert 'href="gpt_oss/gpt-oss-120b.html#verified-gpt-oss-120b"' in supported_models
    assert "./nightly/pages/models/gpt_oss/gpt-oss-20b.mdx" in nav
    assert "./nightly/pages/models/gpt_oss/gpt-oss-120b.mdx" in nav
    assert "./nightly/pages/models/nemotron/nemotron3-ultra.mdx" in nav
    for retired_doc in generator.RETIRED_COMBINED_MODEL_DOCS:
        assert not (REPO_ROOT / "docs" / retired_doc).exists()
        assert not (REPO_ROOT / "docs/fern/versions/nightly/pages" / Path(retired_doc).with_suffix(".mdx")).exists()
    assert "Model Verification Catalog" not in nav
    assert not (REPO_ROOT / "docs/model-verification/index.md").exists()
    assert not (REPO_ROOT / "docs/fern/versions/nightly/pages/model-verification/index.mdx").exists()
    assert not list((REPO_ROOT / "docs/model-verification/models").glob("*.md"))
    assert not list((REPO_ROOT / "docs/fern/versions/nightly/pages/model-verification/models").glob("*.mdx"))


def test_normalized_commands_equal_card_scalars(catalog: dict[str, object]) -> None:
    for model in catalog["models"]:
        with (REPO_ROOT / model["source_card"]).open(encoding="utf-8") as stream:
            card = yaml.safe_load(stream)
        for entry in model["entries"]:
            node = card
            for part in entry["source_pointer"].split("."):
                if "[" in part:
                    key, index = part[:-1].split("[")
                    node = node[key][int(index)]
                else:
                    node = node[part]
            source_commands = node.get("commands")
            if source_commands is None and node.get("command") is not None:
                source_commands = [node["command"]]
            if source_commands is None:
                source_commands = []
            assert entry["commands"] == [command.strip() for command in source_commands]


@pytest.mark.parametrize("fern", [False, True])
def test_generated_comments_match_output_format(generator: ModuleType, catalog: dict[str, object], fern: bool) -> None:
    directory = generator.render_supported_models_page(catalog, REPO_ROOT, fern=fern)
    section = generator.render_model_section([_models(catalog)["qwen3-30b-a3b"]], fern=fern)
    if fern:
        assert directory.startswith(generator.FERN_GENERATED_NOTICE)
        assert "{/* pragma: allowlist secret */\n        }" in directory
        assert section.startswith(generator.FERN_MODEL_SECTION_START)
        assert section.rstrip().endswith(generator.FERN_MODEL_SECTION_END)
        assert "<!--" not in directory + section
    else:
        assert directory.startswith(generator.GENERATED_NOTICE)
        assert "<!-- pragma: allowlist secret -->" in directory
        assert section.startswith(generator.MODEL_SECTION_START)
        assert section.rstrip().endswith(generator.MODEL_SECTION_END)
        assert "{/*" not in directory + section


@pytest.mark.parametrize("fern", [False, True])
def test_commands_and_paragraphs_match_output_format(
    generator: ModuleType, catalog: dict[str, object], fern: bool
) -> None:
    command = 'echo "${MODEL}" && printf "{a,b}\\n"\necho done'
    expected_result = 'First line.\nSecond line with <value>, {"loss": 0.5} and ${MODEL}.\n'
    entry = dict(_models(catalog)["qwen3-30b-a3b"]["entries"][0])
    entry.update(commands=[command], expected_result=expected_result)
    page = "\n".join(generator._model_combination_detail(entry, heading_level=4, fern=fern))
    escaped_command = html.escape(command)
    if fern:
        escaped_command = escaped_command.replace("{", "&#123;").replace("}", "&#125;")
        assert (
            "<p>First line. Second line with &lt;value&gt;, "
            "&#123;&quot;loss&quot;: 0.5&#125; and $&#123;MODEL&#125;.</p>"
        ) in page
        assert "\n</p>" not in page
    else:
        assert f"<p>{html.escape(expected_result)}</p>" in page
    assert f'<code class="language-bash">{escaped_command}</code>' in page
    assert html.unescape(escaped_command) == command


def test_all_fern_model_outputs_use_mdx_markers(generator: ModuleType, catalog: dict[str, object]) -> None:
    outputs = generator.expected_outputs(REPO_ROOT, catalog)
    fern_pages = {path: page for path, page in outputs.items() if path.suffix == ".mdx"}
    assert len(fern_pages) == len(catalog["models"]) + 1
    for path, page in fern_pages.items():
        if path.name == "README.mdx":
            assert page.startswith(generator.FERN_GENERATED_NOTICE)
        else:
            assert page.count(generator.FERN_MODEL_SECTION_START) == 1
            assert page.count(generator.FERN_MODEL_SECTION_END) == 1
        assert "<!--" not in page
        assert "\n</p>" not in page
    for path, page in outputs.items():
        if path.suffix == ".md":
            assert "{/*" not in page


def _load_recipe_metadata() -> ModuleType:
    spec = importlib.util.spec_from_file_location("model_verification_recipe_metadata", RECIPE_METADATA_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {RECIPE_METADATA_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _command_strings(node: object) -> list[str]:
    if isinstance(node, dict):
        commands = []
        for key, value in node.items():
            if key in {"command", "commands"} and isinstance(value, str):
                commands.append(value)
            elif key in {"command", "commands"} and isinstance(value, list):
                commands.extend(item for item in value if isinstance(item, str))
                commands.extend(_command_strings([item for item in value if not isinstance(item, str)]))
            else:
                commands.extend(_command_strings(value))
        return commands
    if isinstance(node, list):
        return [command for item in node for command in _command_strings(item)]
    return []


def test_non_benchmark_card_commands_do_not_launch_benchmark_recipes() -> None:
    recipe_metadata = _load_recipe_metadata()
    offenders = []
    for card_path in sorted(REPO_ROOT.glob("examples/model_verification_cards/*/card.yaml")):
        card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
        for item_name, item in (card.get("items") or {}).items():
            if item_name in BENCHMARK_ITEMS:
                continue
            for command in _command_strings(item):
                for recipe_name in re.findall(r"--recipe[=\s]+(\S+)", command):
                    if recipe_metadata.resolved_benchmark_recipe_metadata(recipe_name) is not None:
                        offenders.append(f"{card_path.parent.name}/{item_name}: {recipe_name}")

    assert offenders == []


def test_conversion_only_card_keeps_interactive_import_export_controls(
    generator: ModuleType, catalog: dict[str, object]
):
    model = _models(catalog)["kimi-k3"]
    expected = {"hf_to_megatron_cpu", "hf_to_megatron_gpu", "megatron_to_hf_cpu", "megatron_to_hf_gpu"}
    assert {entry["workflow"] for entry in model["entries"]} == expected
    for fern in (False, True):
        page = generator.render_model_section([model], fern=fern)
        assert 'class="verification-model-explorer"' in page
        assert 'data-capability-tab="import-export"' in page
        assert 'data-capability-tab="pretrain"' not in page
        assert page.count('class="verification-model-detail"') == 4
