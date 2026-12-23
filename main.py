"""API HTTP do text-purifier.

Endpoints:
  GET  /                  interface web
  GET  /health            verificação simples
  GET  /status            diagnóstico (Tesseract, IA local, bibliotecas)
  POST /jobs              inicia processamento assíncrono (retorna job_id)
  GET  /jobs/{id}         progresso (etapas, páginas lidas, IA em tempo real, estimativa de término)
  GET  /jobs/{id}/result  texto final (Markdown)
  GET  /jobs/{id}/report  relatório de status do processamento (Markdown)
  GET  /jobs/{id}/pages/{n}        texto reconhecido e dados da leitura da página
  GET  /jobs/{id}/pages/{n}/image  página original (JPEG)
  POST /process           processamento síncrono; devolve o texto e o cabeçalho X-Job-Id

Só há um processamento por vez: iniciar outro cancela o que estiver em andamento.
"""

import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from typing import Any, Dict, Optional

import psutil
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from purifier import APP_NAME, VERSION, config, llm
from purifier.cancel import Cancelled
from purifier.pipeline import InputError, library_versions, run, shutdown_executor, tesseract_info
from purifier.preview import PageStore, PreviewUnavailable, shutdown_preview
from purifier.progress import Tracker

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("text_purifier")

app = FastAPI(title=APP_NAME, version=VERSION)
INDEX_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")

JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
JOB_TTL = 6 * 3600        # prazo máximo de guarda do resultado e do PDF usado na comparação
PURGE_INTERVAL = 300
WORK_PREFIX = "text-purifier-"
_STOP = threading.Event()


def _save_upload(file: UploadFile) -> str:
    filename = file.filename or "arquivo.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Arquivo inválido. Envie um PDF.")
    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    try:
        size, head = 0, b""
        while chunk := file.file.read(1 << 20):
            if not head:
                head = chunk[:1024]
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(status_code=413, detail=f"Arquivo excede {config.MAX_UPLOAD_MB} MB.")
            tmp.write(chunk)
        tmp.close()
        if b"%PDF" not in head:
            raise HTTPException(status_code=415, detail="Arquivo inválido: não é um PDF.")
        return tmp.name
    except BaseException:
        tmp.close()
        _remove(tmp.name)
        raise


def _remove(path: Optional[str]) -> None:
    if path:
        try:
            os.remove(path)
        except Exception:
            pass


def _options(anon: bool, llm_flag: bool, llm_vision: bool, page_start: Optional[int], page_end: Optional[int],
             password: Optional[str], operador: Optional[str], remove_repeated: Optional[bool]) -> Dict[str, Any]:
    return {
        "anon": anon, "use_llm": llm_flag, "use_vision": llm_vision,
        "page_start": page_start, "page_end": page_end,
        "password": (password or "").strip(), "operator": (operador or "").strip()[:120],
        "remove_repeated": config.REMOVE_REPEATED_DEFAULT if remove_repeated is None else remove_repeated,
    }


def _client_ip(request: Request) -> Optional[str]:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else None


def _supersede(job: Dict[str, Any]) -> None:
    """Registra o job e encerra todos os outros: cancela os ativos e descarta o PDF dos concluídos."""
    with JOBS_LOCK:
        others = list(JOBS.values())
        JOBS[job["id"]] = job
        for other in others:
            other["tracker"].token.cancel("Cancelado: um novo processamento foi iniciado.")
        finished = [o for o in others if o["finished_at"]]

    def discard() -> None:
        for other in finished:
            other["store"].close()

    threading.Thread(target=discard, name="descarte", daemon=True).start()


def _new_job(tmp_path: str, filename: str, options: Dict[str, Any], client_ip: Optional[str]) -> Dict[str, Any]:
    job = {"id": uuid.uuid4().hex[:12], "status": "queued", "tracker": Tracker(options), "store": PageStore(),
           "filename": filename, "tmp_path": tmp_path, "options": options, "client_ip": client_ip,
           "created_at": time.time(), "finished_at": None, "result": None, "report": None,
           "output_name": None, "report_name": None, "summary": None, "error": None}
    job["store"].own_file(tmp_path)
    _supersede(job)
    return job


def _execute(job: Dict[str, Any]) -> None:
    status: Dict[str, Any] = {}
    try:
        r = run(job["tmp_path"], job["filename"], job["options"], job["tracker"], job["client_ip"], job["id"],
                job["store"])
        status = {"status": "done", "result": r.markdown, "report": r.report, "output_name": r.output_name,
                  "report_name": r.report_name, "summary": r.summary}
    except Cancelled as exc:
        logger.info("Job %s cancelado", job["id"])
        status = {"status": "cancelled", "error": str(exc)}
    except InputError as exc:
        status = {"status": "error", "error": str(exc), "http": 400}
    except Exception as exc:
        logger.exception("Falha no processamento do job %s", job["id"])
        status = {"status": "error", "error": f"Falha inesperada: {type(exc).__name__}: {exc}", "http": 500}
    finally:
        job["options"] = {}  # não mantém a senha do PDF na memória
        with JOBS_LOCK:
            job.update(status, finished_at=time.time())
            keep = job["status"] == "done" and not job["tracker"].token.cancelled
        if not keep:
            job["store"].close()


def _get_job(job_id: str) -> Dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Processamento não encontrado.")
    return job


def _purge_jobs() -> None:
    now = time.time()
    with JOBS_LOCK:
        expired = [j for j in JOBS.values() if j["finished_at"] and now - j["finished_at"] > JOB_TTL]
        for job in expired:
            JOBS.pop(job["id"], None)
    for job in expired:
        job["store"].close()


def _janitor() -> None:
    while not _STOP.wait(PURGE_INTERVAL):
        try:
            _purge_jobs()
        except Exception:
            logger.exception("Falha na limpeza periódica")


def _prepare_work_dir() -> None:
    """Pasta temporária exclusiva deste servidor; remove as deixadas por execuções interrompidas."""
    base = tempfile.gettempdir()
    for name in os.listdir(base):
        pid = name[len(WORK_PREFIX):] if name.startswith(WORK_PREFIX) else ""
        if pid.isdigit() and (int(pid) == os.getpid() or not psutil.pid_exists(int(pid))):
            shutil.rmtree(os.path.join(base, name), ignore_errors=True)
    path = os.path.join(base, f"{WORK_PREFIX}{os.getpid()}")
    os.makedirs(path, mode=0o700, exist_ok=True)
    tempfile.tempdir = path


@app.on_event("startup")
def _startup() -> None:
    _prepare_work_dir()
    threading.Thread(target=_janitor, name="limpeza", daemon=True).start()


@app.on_event("shutdown")
def _shutdown() -> None:
    _STOP.set()
    with JOBS_LOCK:
        jobs = list(JOBS.values())
    for job in jobs:
        job["tracker"].token.cancel("Servidor encerrado.")
    shutdown_executor()
    shutdown_preview()
    work_dir, tempfile.tempdir = tempfile.tempdir, None
    if work_dir and os.path.basename(work_dir).startswith(WORK_PREFIX):
        shutil.rmtree(work_dir, ignore_errors=True)


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    with open(INDEX_FILE, encoding="utf-8") as fh:
        return HTMLResponse(fh.read())


@app.get("/health", response_class=PlainTextResponse)
def health() -> PlainTextResponse:
    return PlainTextResponse("ok")


@app.get("/status")
def status(check_llm: bool = True) -> JSONResponse:
    info: Dict[str, Any] = {
        "app": APP_NAME, "version": VERSION, "workers": config.WORKERS,
        "always_ocr": config.ALWAYS_OCR, "tesseract": tesseract_info(refresh=True),
        "libraries": library_versions(),
    }
    if check_llm:
        info["llm"] = llm.discover(timeout=5)
    return JSONResponse(info)


@app.post("/jobs")
def create_job(
    request: Request,
    file: UploadFile = File(...),
    anon: bool = Form(False),
    llm: bool = Form(False),
    llm_vision: bool = Form(False),
    page_start: Optional[int] = Form(None),
    page_end: Optional[int] = Form(None),
    password: Optional[str] = Form(None),
    operador: Optional[str] = Form(None),
    remove_repeated: Optional[bool] = Form(None),
) -> JSONResponse:
    tmp_path = _save_upload(file)
    options = _options(anon, llm, llm_vision, page_start, page_end, password, operador, remove_repeated)
    job = _new_job(tmp_path, file.filename or "arquivo.pdf", options, _client_ip(request))
    threading.Thread(target=_execute, args=(job,), name=f"job-{job['id']}", daemon=True).start()
    return JSONResponse({"job_id": job["id"]})


@app.get("/jobs/{job_id}")
def job_status(job_id: str) -> JSONResponse:
    job = _get_job(job_id)
    status = job["status"]  # lido antes do restante: "done" garante que o resumo já está preenchido
    data = {k: job[k] for k in ("id", "filename", "output_name", "report_name", "summary", "error")}
    progress = job["tracker"].snapshot()
    if status not in ("done", "error", "cancelled"):
        status = "running" if progress["state"] == "running" else "queued"
    data.update(status=status, progress=progress, phase=progress["detail"],
                done=progress["pages_read"], total=progress["pages_total"] or 0)
    return JSONResponse(data)


def _file_response(job: Dict[str, Any], content_key: str, name_key: str) -> PlainTextResponse:
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail=job.get("error") or "Processamento ainda não concluído.")
    return PlainTextResponse(job[content_key], media_type="text/markdown; charset=utf-8",
                             headers={"Content-Disposition": f'attachment; filename="{job[name_key]}"',
                                      "X-Job-Id": job["id"]})


@app.get("/jobs/{job_id}/result", response_class=PlainTextResponse)
def job_result(job_id: str) -> PlainTextResponse:
    return _file_response(_get_job(job_id), "result", "output_name")


@app.get("/jobs/{job_id}/report", response_class=PlainTextResponse)
def job_report(job_id: str) -> PlainTextResponse:
    return _file_response(_get_job(job_id), "report", "report_name")


@app.get("/jobs/{job_id}/pages/{page}")
def job_page(job_id: str, page: int) -> JSONResponse:
    try:
        data = _get_job(job_id)["store"].page(page)
    except PreviewUnavailable as exc:
        raise HTTPException(status_code=410, detail=str(exc))
    if data is None:
        raise HTTPException(status_code=404, detail="Página ainda não lida.")
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


@app.get("/jobs/{job_id}/pages/{page}/image")
def job_page_image(job_id: str, page: int, side: int = Query(1800, ge=300, le=3500)) -> Response:
    try:
        image = _get_job(job_id)["store"].image(page, side)
    except PreviewUnavailable as exc:
        raise HTTPException(status_code=410, detail=str(exc))
    except Exception as exc:
        logger.exception("Falha ao renderizar a página %s para comparação", page)
        raise HTTPException(status_code=500, detail=f"Não foi possível exibir a página: {exc}")
    return Response(image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/process", response_class=PlainTextResponse)
def process_pdf(
    request: Request,
    file: UploadFile = File(...),
    anon: bool = Form(False),
    llm: bool = Form(False),
    llm_vision: bool = Form(False),
    page_start: Optional[int] = Form(None),
    page_end: Optional[int] = Form(None),
    password: Optional[str] = Form(None),
    operador: Optional[str] = Form(None),
    remove_repeated: Optional[bool] = Form(None),
) -> PlainTextResponse:
    tmp_path = _save_upload(file)
    options = _options(anon, llm, llm_vision, page_start, page_end, password, operador, remove_repeated)
    job = _new_job(tmp_path, file.filename or "arquivo.pdf", options, _client_ip(request))
    _execute(job)
    if job["status"] == "error":
        raise HTTPException(status_code=job["http"], detail=job["error"])
    return _file_response(job, "result", "output_name")
