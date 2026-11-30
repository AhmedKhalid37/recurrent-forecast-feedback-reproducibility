# OpenAI Codex: verify a staged submission package and create clean upload ZIPs.
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

from .package import manifest, scan, sha, zip_dir


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_notebook(notebook):
    doc=read(notebook)
    code=[c for c in doc["cells"] if c["cell_type"]=="code"]
    assert all(c["execution_count"] and c["outputs"] for c in code)
    assert not any(x["output_type"]=="error" for c in code for x in c["outputs"])
    outputs=[x for c in code for x in c["outputs"]]
    assert any(x["output_type"]=="display_data" for x in outputs)
    return dict(executed_code_cells=len(code),output_objects=len(outputs))


def text_of_pdf(path):
    info=subprocess.check_output(["pdfinfo",str(path)],text=True)
    pages=int(next(l.split(":",1)[1] for l in info.splitlines() if l.startswith("Pages:")))
    return info,pages


def copy_source(src,dst,with_pdf=False):
    dst.mkdir(parents=True,exist_ok=True)
    for p in src.iterdir():
        if p.is_file() and p.suffix in ({".tex",".png",".cls",".bst",".pdf"} if with_pdf else {".tex",".png",".cls",".bst"}):
            shutil.copy2(p,dst/p.name)


def preserve_members(original, revised, prefixes, explicit=()):
    with ZipFile(original) as old, ZipFile(revised) as new:
        old_names=set(old.namelist())
        new_names=set(new.namelist())
        assert old_names <= new_names, f"Missing ZIP members: {sorted(old_names-new_names)}"
        selected=[name for name in old_names if name in explicit or name.startswith(prefixes)]
        changed=[name for name in selected if old.read(name)!=new.read(name)]
        assert not changed, f"Changed locked ZIP members: {changed}"
    return len(selected)


def notebook_has_figure(notebook, figure):
    outputs=[output for cell in read(notebook)["cells"] for output in cell.get("outputs",[])]
    pngs=[o["data"]["image/png"] for o in outputs if "image/png" in o.get("data",{})]
    assert any(base64.b64decode(png)==figure for png in pngs), notebook


def check_revision(output, locked, clean, proof, build, include_bundle):
    original_results=locked/"Results"
    results=output/"Results"
    fixed=results/"lead_errors.png"
    frozen=[p.relative_to(original_results) for p in original_results.rglob("*") if p.is_file()]
    assert all(sha(results/p)==sha(original_results/p) for p in frozen)
    assert sha(output/"BAI301_RUN_CODE.bundle")==sha(locked/"BAI301_RUN_CODE.bundle")
    figure=fixed.read_bytes()
    assert figure==(original_results/fixed.name).read_bytes()
    assert sha(output/"BAI301_Presentation.pptx")==sha(locked/"BAI301_Presentation.pptx")
    packages=("BAI301_Code_Presentation_Report.zip","BONUS_Anonymous_Supplement.zip","BONUS_NCA_Overleaf_Project.zip")
    kept_course=preserve_members(locked/packages[0],output/packages[0],("evidence/",),
                                ("RUN_SELECTION.json","verification.json"))
    kept_blind=preserve_members(locked/packages[1],output/packages[1],("run/","tables/"))
    assert all(sha(output/name)==sha(locked/name) for name in (*packages[1:], "BONUS_NCA_Anonymous.pdf", "BONUS_Identifying_Title_Page.pdf"))
    with ZipFile(output/packages[0]) as z:
        assert z.testzip() is None
        for name in ("BAI301_Final_Paper.pdf","BAI301_Presentation.pptx","BAI301_Final_Submission_EXECUTED.ipynb"):
            assert z.read(name)==(output/name).read_bytes()
        for name in ("BONUS_NCA_Anonymous.pdf","BONUS_Identifying_Title_Page.pdf"):
            assert z.read("Optional_Bonus_Instructor_Copy/"+name)==(output/name).read_bytes()
        bundles=[p for p in z.namelist() if p.endswith(".bundle")]
        assert bundles==(["BAI301_RUN_CODE.bundle"] if include_bundle else [])
        if include_bundle:
            assert z.read(bundles[0])==(output/bundles[0]).read_bytes()
        assert all(z.read("analysis_outputs/"+p.as_posix())==(results/p).read_bytes() for p in frozen)
        assert z.read("analysis_outputs/lead_errors.png")==figure
        assert z.read("Course_Editable_Source/lead_errors.png")==figure
        for name in ("posthoc_gradient_norms.csv", "posthoc_gradient_audit.json", "hardware_verification.json", "posthoc_training_timing.csv"):
            assert z.read("analysis_outputs/"+name)==(results/name).read_bytes()
        for name in ("posthoc_gradient_norms.csv", "posthoc_gradient_audit.json", "posthoc_training_timing.csv"):
            assert (clean/"reproduced_analysis"/name).read_bytes()==(results/name).read_bytes()
    with ZipFile(output/"BAI301_Presentation.pptx") as z:
        assert any(z.read(p)==figure for p in z.namelist() if p.startswith("ppt/media/") and p.endswith(".png"))
    assert (output/"Course_Editable_Source/lead_errors.png").read_bytes()==figure
    assert (output/"Bonus_Editable_Source/lead_errors.png").read_bytes()==figure
    with ZipFile(output/packages[2]) as z:
        assert z.testzip() is None
        assert all(z.read(n)==(output/"Bonus_Editable_Source"/n).read_bytes() for n in z.namelist())
    blind=build/"fresh_blind_extract"
    blind.mkdir()
    with ZipFile(output/packages[1]) as z:
        assert z.testzip() is None and z.read("lead_errors.png")==figure
        z.extractall(blind)
    scan(blind,True)
    blind_proof=blind/"Replication_fresh_proof.ipynb"
    subprocess.check_call([sys.executable,str(Path(__file__).with_name("execute_notebook.py").resolve()),
                           "Replication.ipynb",blind_proof.name],cwd=blind)
    notebook_has_figure(blind/"Replication_EXECUTED.ipynb",figure)
    notebook_has_figure(blind_proof,figure)
    notebook_has_figure(output/"BAI301_Final_Submission_EXECUTED.ipynb",figure)
    notebook_has_figure(proof,figure)
    assert (clean/"reproduced_analysis/lead_errors.png").read_bytes()==figure
    return dict(unchanged_result_files=len(frozen), unchanged_course_evidence_members=kept_course,
                unchanged_blind_evidence_members=kept_blind, lead_figure_sha256=hashlib.sha256(figure).hexdigest(),
                fresh_blind_notebook=check_notebook(blind_proof), standalone_and_packaged_copies_match=True,
                deck_unchanged=True, reproduced_posthoc_gradient_files_match=True, reproduced_posthoc_timing_file_matches=True,
                bonus_packages_unchanged=True)


def smoke_bundle(clean, build):
    checkout=clean/"retrain"
    bundle=clean/"BAI301_RUN_CODE.bundle"
    tag="bai301-rtx-rerun-code"
    subprocess.run(["git", "clone", "--quiet", "--branch", tag, str(bundle), str(checkout)], check=True, timeout=60, cwd=clean)
    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=checkout).strip()
    assert commit=="2f38eb363aeaad616dbf47a9afff0b3677ad76d4"
    started=perf_counter()
    with (build/"bundle_smoke.log").open("wb") as log:
        subprocess.run([sys.executable,"-m","bai301_run.run","--output","outputs/smoke","--smoke"],
                       check=True, timeout=420, cwd=checkout, stdout=log, stderr=subprocess.STDOUT)
    run,=list((checkout/"outputs/smoke").glob("exp_*"))
    assert read(run/"config.json")["PRESET"]=="smoke"
    repeats=read(run/"repeatability.json")
    assert set(repeats)=={"RNN","LSTM","GRU","ESN","N-HiTS","PatchTST"}
    records=[read(path) for path in (run/"fits").glob("*/*/record.json")]
    assert len(records)==38 and all(r["status"]=="ok" for r in records)
    assert max(diff for model in repeats.values() for diff in model.values())<=1e-6
    return dict(passed=True, training_tag=tag, source_commit=commit, smoke_run_id=run.name,
                successful_smoke_records=len(records), repeated_families=len(repeats),
                elapsed_seconds=round(perf_counter()-started,2))


def finalize(build, locked_release=None, include_bundle=False):
    course=build/"packets/course"
    anon=build/"packets/anon"
    results=build/"results"
    src=build/"course_source"
    bonus=build/"bonus_source"
    study=build/"study"
    output=build/"deliverables"
    output.mkdir(exist_ok=False)
    case=read(course/"RUN_SELECTION.json")
    entry=course/"BAI301_Final_Submission_EXECUTED.ipynb"
    checks={"notebook":check_notebook(entry),"evidence_case":case}
    final_pdfs=(src/"BAI301_Final_Paper.pdf",bonus/"review/BONUS_NCA_Anonymous.pdf",
                bonus/"BONUS_Identifying_Title_Page.pdf",study/"BAI301_Study_Sheet.pdf")
    info={}
    for p in final_pdfs:
        metadata,count=text_of_pdf(p)
        info[p.name]=count
        if p.name=="BONUS_NCA_Anonymous.pdf":
            assert not any(line.startswith("Author:") and line.split(":",1)[1].strip() for line in metadata.splitlines())
        shutil.copy2(p,output/p.name)
    checks["pdf_pages"]=info
    assert info["BAI301_Study_Sheet.pdf"]==2
    assert info["BONUS_Identifying_Title_Page.pdf"]==1
    shutil.copy2(entry,output/entry.name)
    shutil.copy2(study/"BAI301_Presentation.pptx",output/"BAI301_Presentation.pptx")
    copy_source(src,output/"Course_Editable_Source")
    copy_source(bonus/"review",output/"Bonus_Editable_Source")
    shutil.copy2(bonus/"BONUS_Identifying_Title_Page.tex",output/"Bonus_Editable_Source_Identifying_Title_Page.tex")
    shutil.copy2(study/"BAI301_Study_Sheet.tex",output/"BAI301_Study_Sheet.tex")
    shutil.copy2(build/"BAI301_RUN_CODE.bundle",output/"BAI301_RUN_CODE.bundle")
    shutil.copy2(build/"CLAIM_TO_EVIDENCE.csv",output/"CLAIM_TO_EVIDENCE.csv")
    shutil.copy2(course/"LITERATURE_VERIFICATION.md",output/"LITERATURE_VERIFICATION.md")
    if case["archived"]:
        shutil.copy2(results/"archive-verification.json",output/"archive-verification.json")
    else:
        shutil.copy2(build/"verification.json",output/"verification.json")
    for name in ("RUN_PROTOCOL.md","REPORTING_AMENDMENT.md","CHANGE_LOG.md","README.md","RUN_SELECTION.json"):
        shutil.copy2(course/name,output/name)
    standalone=output/"Results"
    standalone.mkdir()
    for p in results.iterdir():
        if p.suffix in {".json",".csv",".png"}:
            shutil.copy2(p,standalone/p.name)
        elif p.name=="three_seed_reference" and p.is_dir():
            shutil.copytree(p,standalone/p.name)
    copy_source(src,course/"Course_Editable_Source")
    shutil.copy2(build/"CLAIM_TO_EVIDENCE.csv",course/"CLAIM_TO_EVIDENCE.csv")
    coursework_bonus=course/"Optional_Bonus_Instructor_Copy"
    coursework_bonus.mkdir()
    shutil.copy2(bonus/"review/BONUS_NCA_Anonymous.pdf",coursework_bonus/"BONUS_NCA_Anonymous.pdf")
    shutil.copy2(bonus/"BONUS_Identifying_Title_Page.pdf",coursework_bonus/"BONUS_Identifying_Title_Page.pdf")
    course_analysis=course/"analysis_outputs"
    course_analysis.mkdir()
    for p in standalone.iterdir():
        if p.is_dir():
            shutil.copytree(p,course_analysis/p.name)
        else:
            shutil.copy2(p,course_analysis/p.name)
    (course/"reproduced_analysis").rename(build/"clean_notebook_analysis")
    scan(course)
    scan(anon,True)
    manifest(course,{"archive":case["archived"],"evidence":case["run_id"]})
    course_zip=output/"BAI301_Code_Presentation_Report.zip"
    blind_zip=output/"BONUS_Anonymous_Supplement.zip"
    zip_dir(course,course_zip)
    overleaf=output/"BONUS_NCA_Overleaf_Project.zip"
    if locked_release:
        for archive in (blind_zip,overleaf):
            shutil.copy2(locked_release/archive.name,archive)
    else:
        zip_dir(anon,blind_zip)
        zip_dir(output/"Bonus_Editable_Source",overleaf)
    checks["ZIPs"]={p.name:{"bytes":p.stat().st_size,"sha256":sha(p)} for p in (course_zip,blind_zip,overleaf)}
    clean=build/"fresh_extract"
    clean.mkdir()
    with ZipFile(course_zip) as z:
        z.extractall(clean)
        # The delivered standalone is the uploaded archive's own PDF member.
        standalone_report=output/"BAI301_Final_Paper.pdf"
        packaged_report=z.read(standalone_report.name)
        assert standalone_report.read_bytes()==packaged_report
        standalone_report.write_bytes(packaged_report)
        checks["course_pdf_zip_and_standalone_sha256"]=hashlib.sha256(packaged_report).hexdigest()
    manifest_rows=read(clean/"MANIFEST.json")["files"]
    assert all(sha(clean/r["path"])==r["sha256"] for r in manifest_rows)
    proof=clean/"fresh-proof.ipynb"
    started=perf_counter()
    subprocess.check_call([sys.executable,"-m","bai301_run.execute_notebook",
                           "BAI301_Final_Submission.ipynb",proof.name],cwd=clean)
    checks["fresh_zip_test"]=check_notebook(proof)
    checks["fresh_zip_test"]["elapsed_seconds"]=round(perf_counter()-started,2)
    if locked_release:
        checks["locked_release_revision"]=check_revision(output,locked_release,clean,proof,build,include_bundle)
    if include_bundle:
        checks["fresh_bundle_smoke"]=smoke_bundle(clean,build)
    chosen_label=("Verified historical integrated RTX evidence" if case["archived"] else
                  f"Verified RTX rerun, {case['reported_factorial_seeds']}-seed factorial and five-seed follow-up")
    (output/"UPLOAD_LIST.md").write_text(
        "# Moodle upload list\n\n"
        "1. Upload **BAI301_Final_Paper.pdf** as the report PDF.\n"
        "2. Upload **BAI301_Code_Presentation_Report.zip** as the ZIP. It includes the report, presentation, executed notebook, reproducible code and evidence.\n"
        "3. The ZIP contains an instructor copy of the optional manuscript and its separate title page. If Moodle has a distinct bonus-material field, use **BONUS_NCA_Anonymous.pdf** and **BONUS_Anonymous_Supplement.zip** there as permitted.\n\n"
        f"Evidence: {chosen_label}. The main ZIP is {course_zip.stat().st_size/1_000_000:.1f} MB. "
        +("The authors confirmed that Moodle can accept it. " if locked_release else "An account-level Moodle size limit was not supplied. ")+
        "The course brief accepts a repository link or notebook as code, subject to the options visible in Moodle. Only the authors upload.\n",
        encoding="utf-8")
    (output/"FINAL_CHECKLIST.md").write_text(
        "# Final checks and grading limits\n\n"
        f"Evidence used: {chosen_label}.\n\n"
        "- **CLO a — partly met.** The application, series, distributions, baseline and error direction are documented. An advance declaration cannot be demonstrated.\n"
        "- **CLO b — partly met.** The clean notebook verifies and regenerates the shipped evidence. It declares AI assistance and model sources. "
        +("Historical full-model arrays were unavailable for independent model metric recomputation.\n" if case["archived"] else
          "Independent recomputation from saved predictions is documented in verification.json. The packaged clean replay is not retraining.\n")
        +"- **CLO c — partly met.** Fixed-seed controls, optimizer, checkpoint rules, matched neural budgets and regularization rationale are documented. Prior test exposure prevents meeting the once-only test condition.\n"
        "- **CLO d — partly met.** Error patterns, baselines, seed intervals and model failures are interpreted. Any added metrics are post hoc. "
        +("Archived model MAE and signed errors are unavailable for full-window verification.\n" if case["archived"] else
          "The final run includes pooled NRMSE, MAE and signed error for both splits, plus lead-level and subgroup outcomes.\n")
        +"- **Bonus level 1 — cannot verify.** An anonymous venue-format manuscript and documented paper reading are included. The course-material precondition cannot be certified. The authors must verify each paper they present.\n"
        "- **Bonus level 2 — not met.** The strongest published model was not established for either exact task.\n"
        "- **Bonus level 3 — not met.** The requirements are cumulative. Five-seed follow-ups do not alone establish eligibility.\n\n"
        "Open issues that do not block the coursework upload include incomplete course material, the unknown influence of the prior Kaggle test results, "
        "the unknown origin of the discordant environment snapshot, and the absent exact recipes for the wider reservoir/NVAR checks. "
        "The students must review the disclosure and paper summaries and upload themselves.\n",
        encoding="utf-8")
    checks["scan"]={"course":"no sensitive text patterns","blind":"no author markers or identifying paths"}
    (output/"BUILD_VERIFICATION.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")
    manifest(output,{"archive":case["archived"],"evidence":case["run_id"]})
    print(json.dumps(checks,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build",type=Path)
    parser.add_argument("--locked-release",type=Path)
    parser.add_argument("--include-bundle",action="store_true")
    args=parser.parse_args()
    finalize(args.build,args.locked_release,args.include_bundle)
