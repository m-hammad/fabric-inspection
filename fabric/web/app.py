"""The web app (http://localhost:8005): inspect a photo, decide on the draft, see what waits.

Pages use Jinja2 templates and HTMX (a copy is in static/). The phone page is in phone/ and sends
its photos to /api/inspections. There is no login: a menu says who is working, standing in for a
sign-in, and the app listens on 127.0.0.1 only (see the README's limitations).
"""

import json
import logging
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Protocol
from urllib.parse import urlparse

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session, sessionmaker

from fabric.config import Settings, get_settings
from fabric.erp import service
from fabric.erp.db import connect
from fabric.erp.schema import WORKS, Inspection, MendingEntry
from fabric.erp.seed import PEOPLE
from fabric.faults import fault_kinds, label
from fabric.inspector import Inspector, Look
from fabric.logging_setup import configure_logging
from fabric.pixels import NotAPhoto, read_photo, resize, save_jpeg
from fabric.quality import problem_with

log = logging.getLogger("fabric.web")
HERE = Path(__file__).parent
templates = Jinja2Templates(directory=HERE / "templates")
templates.env.globals.update(
    label=label, kinds=fault_kinds, works=WORKS, days_waiting=service.days_waiting
)
COOKIE = "person"
# Only this app's own files may run. The phone page runs its model as WebAssembly.
PAGE_POLICY = (
    "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; img-src 'self' blob: data:;"
    " object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


class LooksAtPhotos(Protocol):
    limits: Any

    def look(self, photo: np.ndarray) -> Look: ...


class Refused(Exception):
    """Shown to the user as it is."""


def create_app(settings: Settings | None = None, inspector: LooksAtPhotos | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        made = settings or get_settings()
        configure_logging(made.log_level)
        app.state.settings = made
        app.state.inspector = inspector or Inspector(made.models_dir)
        engine = connect(made)
        app.state.sessions = sessionmaker(engine, expire_on_commit=False)
        log.info("ready: model %s", app.state.inspector.limits.version)
        yield
        engine.dispose()

    app = FastAPI(title="Fabric inspection", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    app.mount("/phone", StaticFiles(directory=HERE / "phone", html=True), name="phone")

    @app.middleware("http")
    async def protect(request: Request, call_next):
        """Refuse posts from other sites (a basic guard for an app without a login), and tell the
        browser to run only this app's own scripts."""
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and urlparse(origin).netloc != request.url.netloc:
            return JSONResponse({"detail": "cross-site request refused"}, status_code=403)
        response = await call_next(request)
        if not request.url.path.startswith(("/docs", "/redoc")):  # they load from a CDN
            response.headers["Content-Security-Policy"] = PAGE_POLICY
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    def session(request: Request) -> Iterator[Session]:
        with request.app.state.sessions.begin() as open_session:
            yield open_session

    def person(request: Request) -> str:
        chosen = request.cookies.get(COOKIE, "")
        return PEOPLE[int(chosen)] if chosen in ("0", "1", "2") else PEOPLE[0]

    # "function": the changes are saved before the answer goes out. With FastAPI's usual setting
    # they are saved afterwards, and the page would say "approved" even if saving failed.
    SessionDep = Annotated[Session, Depends(session, scope="function")]
    PersonDep = Annotated[str, Depends(person)]

    def page(request: Request, name: str, context: dict[str, Any], status: int = 200):
        shared = {"person": person(request), "people": PEOPLE, "here": request.url.path}
        return templates.TemplateResponse(request, name, shared | context, status_code=status)

    def result(
        request: Request, db: Session, inspection: Inspection, name: str = "_result.html"
    ) -> HTMLResponse:
        """The photo with its outlines, and the draft or the decision next to it."""
        context = {"i": inspection, "entry": inspection.entry}
        response = page(request, name, context | {"outlines": service.outlines(db, inspection)})
        response.headers["HX-Trigger"] = "drafts-changed"  # the list of waiting drafts loads again
        return response

    def problem(request: Request, text: str):
        """Shown in the page's own place for problems, whatever the form wanted to replace."""
        response = page(request, "_problem.html", {"text": text}, 422)
        response.headers["HX-Retarget"], response.headers["HX-Reswap"] = "#problem", "innerHTML"
        return response

    @app.exception_handler(service.NotAllowed)
    @app.exception_handler(Refused)
    async def explain(request: Request, error: Exception):
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": str(error)}, status_code=422)
        return problem(request, str(error))

    def take_photo(request: Request, upload: UploadFile) -> np.ndarray:
        limit = request.app.state.settings.max_upload_mb
        data = upload.file.read(limit * 1024 * 1024 + 1)
        if len(data) > limit * 1024 * 1024:
            raise Refused(f"The photo is larger than {limit} MB.")
        try:
            photo = read_photo(data)
        except NotAPhoto as error:
            raise Refused(str(error)) from error
        trouble = problem_with(photo, request.app.state.settings)
        if trouble:
            raise Refused(trouble)
        return photo

    def inspect_photo(
        request: Request,
        db: Session,
        place: service.Place,
        upload: UploadFile,
        inspector_name: str,
        **more: Any,
    ) -> Inspection:
        service.check_place(db, place)  # before the slower work
        photo = take_photo(request, upload)
        looker = request.app.state.inspector
        look = looker.look(photo)
        inspection_id = more.pop("inspection_id", None) or uuid.uuid4()
        name = f"{inspection_id}.jpg"
        saved = resize(photo, 1600)
        save_jpeg(saved, request.app.state.settings.uploads_dir / name)
        inspection = service.record(
            db,
            place,
            look,
            photo=name,
            size=(saved.shape[1], saved.shape[0]),
            model=looker.limits.version,
            inspector=inspector_name,
            inspection_id=inspection_id,
            **more,
        )
        log.info("inspection %s: %d marks in %.2f s", inspection.id, len(look.marks), look.seconds)
        return inspection

    # --- Pages ------------------------------------------------------------------------------------

    @app.get("/healthz")
    def healthz(request: Request, db: SessionDep) -> dict[str, str]:
        service.lots_by_date(db)  # fails when the database is down
        return {"status": "ok", "model": request.app.state.inspector.limits.version}

    @app.post("/person")
    def choose_person(request: Request, number: Annotated[int, Form(ge=0, lt=len(PEOPLE))]):
        # Always a page of this app: "//name" would lead to another website.
        back = "/" + urlparse(request.headers.get("referer", "")).path.lstrip("/")
        response = RedirectResponse(back, status_code=303)
        response.set_cookie(COOKIE, str(number), httponly=True, samesite="strict")
        return response

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, db: SessionDep):
        drafts = service.entries(db, "draft")
        return page(
            request, "inspect.html", {"lots": service.lots_by_date(db), "drafts": drafts[:8]}
        )

    @app.post("/inspect", response_class=HTMLResponse)
    def inspect(
        request: Request,
        db: SessionDep,
        who: PersonDep,
        lot_id: Annotated[int, Form()],
        roll: Annotated[int, Form()],
        metre: Annotated[Decimal, Form()],
        photo: Annotated[UploadFile, File()],
    ):
        inspection = inspect_photo(request, db, service.Place(lot_id, roll, metre), photo, who)
        return result(request, db, inspection)

    @app.get("/photos/{inspection_id}")
    def photo(request: Request, db: SessionDep, inspection_id: uuid.UUID):
        inspection = db.get(Inspection, inspection_id)
        path = inspection and request.app.state.settings.uploads_dir / inspection.photo
        if not path or not path.is_file():
            raise HTTPException(404, "no such photo")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private"})

    @app.get("/entries", response_class=HTMLResponse)
    def entries(request: Request, db: SessionDep, status: str = "", lot: int = 0):
        rows = service.entries(db, status or None, lot or None)
        return page(request, "entries.html", {"entries": rows, "status": status, "lot": lot})

    @app.get("/entries/{entry_id}", response_class=HTMLResponse)
    def entry(request: Request, db: SessionDep, entry_id: int):
        found = db.get(MendingEntry, entry_id)
        if found is None:
            raise HTTPException(404, "no such entry")
        return result(request, db, found.inspection, "entry.html")

    @app.post("/entries/{entry_id}/approve", response_class=HTMLResponse)
    def approve(
        request: Request,
        db: SessionDep,
        who: PersonDep,
        entry_id: int,
        kind: Annotated[str, Form()] = "",
        work: Annotated[str, Form()] = "check",
    ):
        if work not in WORKS:
            raise service.NotAllowed("Choose what the menders should do.")
        entry = service.approve(db, entry_id, kind=kind, work=work, by=who)
        return result(request, db, entry.inspection)

    @app.post("/entries/{entry_id}/no-fault", response_class=HTMLResponse)
    def no_fault(request: Request, db: SessionDep, who: PersonDep, entry_id: int):
        entry = service.reject(db, entry_id, by=who)
        return result(request, db, entry.inspection)

    @app.post("/entries/{entry_id}/mended", response_class=HTMLResponse)
    def mended(request: Request, db: SessionDep, who: PersonDep, entry_id: int):
        return page(request, "_row.html", {"e": service.mark_mended(db, entry_id, by=who)})

    @app.post("/inspections/{inspection_id}/missed", response_class=HTMLResponse)
    def missed(
        request: Request,
        db: SessionDep,
        who: PersonDep,
        inspection_id: uuid.UUID,
        kind: Annotated[str, Form()] = "",
        box: Annotated[str, Form()] = "",
    ):
        try:
            left, top, right, bottom = (float(v) for v in box.split(","))
        except ValueError:
            raise service.NotAllowed("Draw a box around the fault first.") from None
        outline = [[left, top], [right, top], [right, bottom], [left, bottom]]
        entry = service.add_missed(db, inspection_id, kind=kind, outline=outline, by=who)
        return result(request, db, entry.inspection)

    @app.get("/lots", response_class=HTMLResponse)
    def lots(request: Request, db: SessionDep):
        rows = service.unmended_lots(db)
        return page(request, "lots.html", {"rows": rows, "today": date.today()})

    @app.get("/model", response_class=HTMLResponse)
    def model(request: Request):
        file = request.app.state.settings.reports_dir / "summary.json"
        summary = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None
        limits = request.app.state.inspector.limits
        return page(request, "model.html", {"summary": summary, "limits": limits})

    # --- For the phone page and other programs ----------------------------------------------------

    @app.get("/api/lots")
    def api_lots(db: SessionDep) -> list[dict[str, Any]]:
        return [
            {
                "id": lot.id,
                "number": lot.number,
                "cloth": lot.cloth,
                "rolls": lot.rolls,
                "metres_per_roll": lot.metres_per_roll,
            }
            for lot in service.lots_by_date(db)
        ]

    @app.post("/api/inspections", status_code=201)
    def api_inspect(
        request: Request,
        db: SessionDep,
        who: PersonDep,
        id: Annotated[uuid.UUID, Form(description="Made by the sender, so a repeat is harmless.")],
        lot_id: Annotated[int, Form()],
        roll: Annotated[int, Form()],
        metre: Annotated[Decimal, Form()],
        photo: Annotated[UploadFile, File()],
        taken_at: Annotated[datetime | None, Form()] = None,
    ):
        known = db.get(Inspection, id)
        if known is None:
            taken = (
                taken_at if taken_at is None or taken_at.tzinfo else taken_at.replace(tzinfo=UTC)
            )
            known = inspect_photo(
                request,
                db,
                service.Place(lot_id, roll, metre),
                photo,
                who,
                source="phone",
                inspection_id=id,
                taken_at=taken,
            )
            status = 201
        else:
            status = 200  # sent before: nothing is recorded twice
        body = {
            "id": str(known.id),
            "entry": known.entry.id if known.entry else None,
            "marks": known.marks,
        }
        return JSONResponse(body, status_code=status)

    return app


app = create_app()
