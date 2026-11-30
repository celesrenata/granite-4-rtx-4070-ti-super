"""scripts/p5_0_docs_check.py: tag resolution, rounding, and failure on a missing path (also used for the P5.1 sources)."""
from __future__ import annotations
from scripts import p5_0_docs_check as dc

SRC = {"s1iso": {"compare": {"A_vs_B": {"diverged": 0, "upper95": 0.0487}}, "arms": [{"label": "X", "n": 60}]}}


def test_tag_matches_and_rounds():
    n, errs = dc.check_text("0<!-- p5:s1iso:compare.A_vs_B.diverged --> and 4.9<!-- p5:s1iso:compare.A_vs_B.upper95 -->", SRC, "t")
    assert n == 2 and len(errs) == 1 and "upper95" in errs[0]  # 0.0487 rounds to 0.0, the doc shows 4.9
    n, errs = dc.check_text("0.05<!-- p5:s1iso:compare.A_vs_B.upper95 --> 60<!-- p5:s1iso:arms[label=X].n -->", SRC, "t")
    assert n == 2 and errs == []


def test_missing_path_and_source_are_errors():
    _, errs = dc.check_text("1<!-- p5:s1iso:compare.nope -->", SRC, "t")
    assert len(errs) == 1
    _, errs = dc.check_text("1<!-- p5:s1mem:x -->", SRC, "t")
    assert len(errs) == 1 and "unknown or missing source" in errs[0]


def test_p5_1_sources_registered():
    assert {"s1iso", "s1mem", "s1fc", "s1audit"} <= set(dc.SOURCES)
    assert {"s2ident", "s2stall", "s2matrix", "s2faults", "s2sess", "s2sverd", "s2idle", "s2res"} <= set(dc.SOURCES)
    assert "docs/p5-1.md" in dc.DOCS
def test_p5_1_stage3a_sources_registered_and_arm_names_resolve():
    assert {"s3amicro", "s3ashuf", "s3astack", "s3ae2e", "s3adev", "s3ancu", "s3afmicro", "s3afe2e", "s3afdev", "s3afp4", "s3afpar",
            "s3afncu", "s3ap4", "s3apar"} <= set(dc.SOURCES)
    src = {"s3amicro": {"arms": {"contig+vec": {"total": {"median_imp_pct": 7.83}}, "w16s8@4096": {"total": {"median_imp_pct": 3.99}}}}}
    n, errs = dc.check_text("7.83<!-- p5:s3amicro:arms.contig+vec.total.median_imp_pct --> 3.99<!-- p5:s3amicro:arms.w16s8@4096.total.median_imp_pct -->",
                            src, "t")
    assert n == 2 and errs == []


def test_stage3b_sources_are_registered_and_resolve():
    assert {"s3bmicro", "s3bbd", "s3bncu", "s3be2e", "s3bmem", "s3bdev", "s3bfdev", "s3bfmicro", "s3bfe2e", "s3bftask", "s3bftask3a",
            "s3bfp4", "s3bfp4s1", "s3bfpar"} <= set(dc.SOURCES)
    assert {"s3cmicro1", "s3cmicro2", "s3cdev", "s3cp4", "s3cp4s1", "s3cp4fp8", "s3ce2e", "s3ctask", "s3cquality"} <= set(dc.SOURCES)
    src = {"s3bftask": {"arms": {"stack": {"tasks_per_gpu_hour": 249.2}}}}
    n, errs = dc.check_text("249.2<!-- p5:s3bftask:arms.stack.tasks_per_gpu_hour -->", src, "t")
    assert n == 1 and errs == []
def test_stage4_sources_are_registered_and_resolve():
    assert {"s4a", "s4b", "s4cdev", "s4cheld", "s4d"} <= set(dc.SOURCES)
    assert "docs/phases.md" in dc.DOCS
    # keys with a dot (P5.0), a colon (w8:bf16-r2) and a hyphen resolve as in the Stage 4 analysis JSON
    src = {"s4a": {"identity": {"prod-binary-vs-P5.0-live-pass0": {"fraction": 0.2611}}, "units": {"w8:bf16-r2": {"metrics": {"risk_accuracy": {"value": 0.575}}}}}}
    n, errs = dc.check_text("0.261<!-- p5:s4a:identity.prod-binary-vs-P5.0-live-pass0.fraction --> 0.575<!-- p5:s4a:units.w8:bf16-r2.metrics.risk_accuracy.value -->", src, "t")
    assert n == 2 and errs == []


def test_p6_tags_resolve_like_p5_tags():
    src = {"s1_reader": {"arms": [{"label": "A", "n": 60}], "p95": 1.234}}
    n, errs = dc.check_text("1.23<!-- p6:s1_reader:p95 --> 60<!-- p6:s1_reader:arms[label=A].n -->", src, "t")
    assert n == 2 and errs == []
    n, errs = dc.check_text("1.3<!-- p6:s1_reader:p95 -->", src, "t")
    assert n == 1 and len(errs) == 1 and "p95" in errs[0]
    _, errs = dc.check_text("1<!-- p6:nope:x -->", src, "t")
    assert len(errs) == 1 and "unknown or missing source" in errs[0]


def test_p6_sources_are_discovered_from_results_dirs(tmp_path):
    d = tmp_path / "docs" / "p6-results" / "s2" / "analysis"
    d.mkdir(parents=True)
    (d / "staging-check.json").write_text('{"reserve_mib": 812}')
    assert dc.p6_sources(tmp_path) == {"s2_staging_check": "docs/p6-results/s2/analysis/staging-check.json"}
    (tmp_path / "docs" / "p6.md").write_text("812<!-- p6:s2_staging_check:reserve_mib -->\n")
    assert dc.main([str(tmp_path)]) == 0
    (tmp_path / "docs" / "p6.md").write_text("813<!-- p6:s2_staging_check:reserve_mib -->\n")
    assert dc.main([str(tmp_path)]) == 1
    assert "docs/p6.md" in dc.DOCS
