"""All commands: `uv run fabric --help` lists them.

Heavy libraries are only loaded by the commands that need them, so the app's image can leave
PyTorch and TensorFlow out.
"""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from fabric.comparing import Maps
from fabric.config import get_settings
from fabric.data.photos import Photo, load_bdfd9, of_split
from fabric.data.prepared import LONGER_SIDE, small_copy
from fabric.data.same_cloth import clean_set
from fabric.faults import fault_kinds
from fabric.logging_setup import configure_logging

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False, help=__doc__)
log = logging.getLogger("fabric.cli")
PHONE_PAGE = Path(__file__).parent / "web" / "phone"


@app.callback()
def main() -> None:
    configure_logging(get_settings().log_level)


def published_photos() -> list[Photo]:
    return load_bdfd9(get_settings().data_dir / "raw" / "bdfd9" / "photos")


def our_photos() -> list[Photo]:
    """The published photos without the look-alikes (see fabric/data/same_cloth.py)."""
    return clean_set(published_photos(), small(), get_settings().data_dir).photos


def small() -> Callable[[Photo], np.ndarray]:
    return functools.partial(small_copy, folder=get_settings().data_dir, longer_side=LONGER_SIDE)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# --- Phase 1: the photos --------------------------------------------------------------------------


@app.command()
def download() -> None:
    """Fetch both photo sets (about 960 MB), check them and unpack them."""
    from fabric.data.download import SOURCES, get

    for source in SOURCES:
        folder = get(source, get_settings().data_dir / "raw")
        typer.echo(
            f"{source.title}\n  by {source.authors} (CC BY 4.0, {source.page})\n  in {folder}"
        )


@app.command()
def photos() -> None:
    """Describe what is in the photos: reports/phase1/photos.md."""
    from fabric.data.report import describe

    published = published_photos()
    found = clean_set(published, small(), get_settings().data_dir)
    result = describe(published, found, small(), get_settings().reports_dir / "phase1")
    typer.echo(f"{sum(result['photos'].values())} photos described in reports/phase1/photos.md")


@app.command("photo-quality")
def photo_quality() -> None:
    """Check the limits for dark and blurred photos: reports/phase1/photo_quality.md."""
    from fabric.data.report import describe_quality

    train = of_split(our_photos(), "train")
    sample = [train[i] for i in np.random.default_rng(0).permutation(len(train))[:200]]
    describe_quality(sample, get_settings(), get_settings().reports_dir / "phase1")
    typer.echo("see reports/phase1/photo_quality.md")


@app.command("simple-method")
def simple_method() -> None:
    """Score the method without learning: reports/phase1/simple_method.md."""
    from fabric.comparing import report_simple_method

    out = get_settings().reports_dir / "phase1"
    result = report_simple_method(of_split(our_photos(), "validation"), small(), out)
    typer.echo(f"found {result['found']:.0%} of the faults; see reports/phase1/simple_method.md")


# --- Phase 2: can a model cheat? ------------------------------------------------------------------


@app.command("cheat-test")
def cheat_test() -> None:
    """Hide the fault and ask for its name again: reports/phase2/cheating.md. About 25 minutes."""
    from fabric.data.report import guesses
    from fabric.finder.shortcut import run

    photos = our_photos()
    run(
        photos,
        small(),
        tuple(fault_kinds()),
        guesses(photos),
        get_settings().reports_dir / "phase2",
    )
    typer.echo("see reports/phase2/cheating.md")


# --- Phase 3: the fault finder in PyTorch ---------------------------------------------------------


@app.command("train-finder")
def train_finder(
    only: Annotated[str, typer.Option(help="Only versions whose name starts like this.")] = "",
    with_corrections: Annotated[
        bool, typer.Option(help="One more version, with the photos corrected in the app added.")
    ] = False,
) -> None:
    """Train all versions of the finder, one after the other. Stop it whenever you like (Ctrl+C):
    the same command continues where it was."""
    from fabric.finder.phase3 import train_all, train_corrected

    settings, kinds = get_settings(), tuple(fault_kinds())
    if not with_corrections:
        train_all(our_photos(), small(), kinds, settings.runs_dir, only)
        return
    corrected = load_bdfd9(settings.data_dir / "corrections")
    if not corrected:
        raise typer.BadParameter("there are no corrected photos yet")
    plan = train_corrected(our_photos(), corrected, small(), kinds, settings.runs_dir)
    typer.echo(f"trained {plan.name}; `fabric compare-finders` compares it with the others")


@app.command("compare-finders")
def compare_finders() -> None:
    """Compare the trained versions and choose one: reports/phase3/validation.md."""
    from fabric.finder.phase3 import compare

    settings = get_settings()
    kinds = tuple(fault_kinds())
    result = compare(
        our_photos(), small(), kinds, settings.runs_dir, settings.reports_dir / "phase3"
    )
    typer.echo(f"chosen: {result['chosen']['version']}; see reports/phase3/validation.md")


@app.command("export-finder")
def export_finder() -> None:
    """Turn the chosen version into models/finder.onnx and check it: reports/phase3/export.json."""
    from fabric.comparing import Marking
    from fabric.finder.export import check_export, export
    from fabric.finder.train import load_finder
    from fabric.inspector import Limits

    settings = get_settings()
    chosen = read_json(settings.reports_dir / "phase3" / "validation.json")["chosen"]
    limits = Limits(
        version=f"{chosen['version']}-{date.today().isoformat()}",
        names=tuple(fault_kinds()),
        longer_side=LONGER_SIDE,
        name_from=chosen["name_from"],
        **chosen["marking"],
    )
    finder = load_finder(settings.runs_dir / chosen["version"] / "best.pt", len(limits.names))
    export(finder, limits, settings.models_dir)
    result = check_export(
        finder,
        settings.models_dir,
        of_split(our_photos(), "validation"),
        small(),
        limits.names,
        Marking(**chosen["marking"]),
        settings.reports_dir / "phase3",
    )
    typer.echo(
        f"models/finder.onnx: {result['megabytes']:.1f} MB; other marks or names on "
        f"{result['photos_with_other_marks_or_names']} of {result['photos']} photos"
    )


# --- Phase 4: the phone version in TensorFlow -----------------------------------------------------


@app.command("train-phone")
def train_phone() -> None:
    """Train the small model twice, with and without the finder's help. A stopped run continues."""
    from fabric.phone.phase4 import train_both

    settings = get_settings()
    kinds = tuple(fault_kinds())
    train_both(our_photos(), small(), kinds, settings.runs_dir, settings.models_dir)


@app.command("compare-phones")
def compare_phones() -> None:
    """Shrink the small models, compare them, and put the best on the phone page:
    reports/phase4/phone.md."""
    from fabric.phone.phase4 import shrink_and_choose

    kinds = tuple(fault_kinds())
    result = shrink_and_choose(our_photos(), small(), kinds, get_settings(), PHONE_PAGE)
    typer.echo(f"chosen: {result['chosen']}; see reports/phase4/phone.md")


# --- The final test -------------------------------------------------------------------------------


@app.command("final-test")
def final_test(
    yes: Annotated[bool, typer.Option("--yes", help="Don't ask first.")] = False,
) -> None:
    """Use the test photos, once, for all methods: reports/phase3/final_test.md."""
    from fabric.comparing import Marking, simple_method
    from fabric.data.photos import load_fabrid
    from fabric.final_test import run
    from fabric.inspector import Inspector
    from fabric.phone.look import PhoneModel, load_limits
    from fabric.pixels import read_photo, resize

    if not yes:
        typer.confirm("The test photos can be used only once. Is everything chosen?", abort=True)
    settings = get_settings()
    versions = read_json(settings.reports_dir / "phase3" / "validation.json")["versions"]
    finder = Inspector(settings.models_dir)
    phone = PhoneModel(PHONE_PAGE / "model" / "phone.tflite")
    phone_limits = load_limits(PHONE_PAGE / "model")
    methods = {
        "simple method": (simple_method, Marking(**versions["simple method"]["marking"]), 1.0),
        "PyTorch finder (app)": (
            lambda photo: Maps(*finder.maps(photo)),
            Marking(finder.limits.mark_from, finder.limits.min_area),
            finder.limits.name_from,
        ),
        "TensorFlow model (phone)": (
            phone.maps,
            Marking(phone_limits["mark_from"], phone_limits["min_area"]),
            phone_limits["name_from"],
        ),
    }
    run(
        methods,
        of_split(our_photos(), "test"),
        load_fabrid(settings.data_dir / "raw" / "fabrid" / "photos"),
        small(),
        lambda photo: resize(read_photo(photo.path), LONGER_SIDE),
        tuple(fault_kinds()),
        settings.reports_dir / "phase3",
    )
    typer.echo("see reports/phase3/final_test.md")


# --- Phase 5: learning from people ----------------------------------------------------------------


@app.command("learn-from-corrections")
def learn_from_corrections() -> None:
    """Turn people's corrections into training examples in data/corrections."""
    from sqlalchemy.orm import Session

    from fabric.erp.db import connect
    from fabric.learning import write_examples

    settings = get_settings()
    with Session(connect(settings)) as session:
        count = write_examples(session, settings.uploads_dir, settings.data_dir / "corrections")
    typer.echo(
        f"{count['photos']} corrected photos in data/corrections: {count['with a fault']} with a "
        f"fault, {count['plain cloth']} of plain cloth"
    )


# --- Phase 6: own photos, the check for CI, and the documents -------------------------------------


@app.command("own-photos")
def own_photos() -> None:
    """Score the finished model on your own photos in data/own: reports/phase6/own_photos.md."""
    from fabric.inspector import Inspector
    from fabric.own_photos import make_folders, run

    settings = get_settings()
    folder = settings.data_dir / "own"
    if make_folders(folder):
        typer.echo(f"Made a folder for every fault in {folder}. Put your photos in, then repeat.")
        return
    result = run(folder, Inspector(settings.models_dir), settings, settings.reports_dir / "phase6")
    typer.echo(
        f"{result['photos']} photos scored; see reports/phase6/own_photos.md, and look at "
        "data/own/marked.jpg to see whether the marks are in the right places"
    )


@app.command("check-model")
def check_model(
    accept: Annotated[bool, typer.Option(help="Save the present results as the new normal.")] = (
        False
    ),
) -> None:
    """Look at a few small photos and fail when a model got worse. CI runs this."""
    from fabric.check import CHECKS, check

    problems = check(CHECKS, get_settings().models_dir, PHONE_PAGE / "model", accept=accept)
    for problem in problems:
        typer.echo(problem, err=True)
    if problems:
        raise typer.Exit(1)
    typer.echo("the new results are saved" if accept else "no model got worse")


@app.command("pick-check-photos")
def pick_check_photos() -> None:
    """Choose the small photos for check-model from the validation photos (done once)."""
    from fabric.check import CHECKS, pick

    count = pick(of_split(our_photos(), "validation"), small(), CHECKS)
    typer.echo(f"{count} photos in {CHECKS}")


@app.command()
def summary(
    check: Annotated[bool, typer.Option(help="Only say whether they are up to date.")] = False,
) -> None:
    """Write the results into README.md, docs/MODEL_CARD.md and the app's model page."""
    from fabric.summary import write

    old = write(get_settings().reports_dir, check=check)
    if check and old:
        typer.echo(f"out of date, run `uv run fabric summary`: {', '.join(old)}", err=True)
        raise typer.Exit(1)
    typer.echo(f"written: {', '.join(old)}" if old else "everything is up to date")


# --- Setting up the app ---------------------------------------------------------------------------


@app.command("init-secrets")
def init_secrets(
    folder: Annotated[Path | None, typer.Option(help="Where to keep the password.")] = None,
    readable_by: Annotated[int, typer.Option(help="Group id of the app's containers.")] = 10001,
) -> None:
    """Make the database password as a file, if there is none. Docker Compose runs this first."""
    from fabric.erp.db import make_password

    made = make_password(folder or get_settings().secrets_dir, readable_by)
    typer.echo("Password made." if made else "Password kept as it was.")


@app.command()
def migrate() -> None:
    """Create or update the tables."""
    from fabric.erp.db import connect
    from fabric.erp.db import migrate as run

    run(connect(get_settings()))
    typer.echo("tables are up to date")


@app.command()
def seed() -> None:
    """Fill the empty tables with made-up suppliers and lots."""
    from sqlalchemy.orm import Session

    from fabric.erp.db import connect
    from fabric.erp.seed import seed_lots

    with Session(connect(get_settings())) as session, session.begin():
        typer.echo(f"{seed_lots(session, today=date.today())} lots added")


@app.command("phone-stamp")
def phone_stamp(
    check: Annotated[bool, typer.Option(help="Only say whether the stamp is right.")] = False,
) -> None:
    """Give the phone page a new version number when its files have changed."""
    from fabric.web.stamp import stamp

    fresh = stamp(PHONE_PAGE, write=not check)
    if check and not fresh:
        raise typer.Exit(1)
    typer.echo("the phone page is up to date" if fresh else "the phone page has a new version")


if __name__ == "__main__":
    app()
