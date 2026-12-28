from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
from pathlib import Path
import tempfile
from typing import Any

import cv2
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import httpx
import numpy as np

from szalvetatar import __version__
from szalvetatar.config import (
    CAMERA_AGENT_URL,
    DATA_DIR,
    DEFAULT_FOLD_DIVISOR,
    FRONTEND_DIST_DIR,
)
from szalvetatar.models.taxonomy import NapkinShape, classify_size_category
from szalvetatar.server.schemas import (
    BoxUpsertRequest,
    BulkClassifyRequest,
    CommitScanRequest,
    ExportZipRequest,
    NapkinRecropRequest,
    NapkinUpdateRequest,
    TagCreateRequest,
)
from szalvetatar.storage import (
    CatalogDedupIndex,
    CatalogRepository,
    CatalogSimilarityIndex,
    Database,
    MediaStore,
    create_full_backup_zip,
    export_napkins_zip,
    import_boxes_from_excel,
)
from szalvetatar.storage.database import normalize_tag_key
from szalvetatar.vision import (
    NapkinClassifier,
    compute_sift_comparison,
    order_quad_points,
    structural_similarity_4rot,
)


def _delete_file_safe(path: Path) -> None:
    try:
        if path.is_file():
            path.unlink()
    except OSError:
        pass


def create_server_app(
    data_dir: str | Path = DATA_DIR,
    camera_agent_url: str = CAMERA_AGENT_URL,
    static_dir: str | Path = FRONTEND_DIST_DIR,
    agent_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    resolved_data = Path(data_dir)
    resolved_static = Path(static_dir)
    agent_base = camera_agent_url.rstrip("/")

    db = Database(resolved_data / "szalvetatar.db")
    db.initialize(seed_tags=True)
    repo = CatalogRepository(db)
    media = MediaStore(resolved_data)
    classifier = NapkinClassifier()
    similarity = CatalogSimilarityIndex(repo=repo, media=media, classifier=classifier)
    dedup = CatalogDedupIndex(repo=repo, media=media)
    dedup.backfill_missing(limit=500)

    owns_client = agent_client is None
    client_holder: dict[str, httpx.AsyncClient | None] = {"client": agent_client}

    def _get_client() -> httpx.AsyncClient:
        c = client_holder["client"]
        if c is None:
            c = httpx.AsyncClient(
                base_url=agent_base,
                timeout=30.0,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
            client_holder["client"] = c
        return c

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if owns_client and client_holder["client"] is not None:
                await client_holder["client"].aclose()
                client_holder["client"] = None

    app = FastAPI(
        title="SzalvétaTár API",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.db = db
    app.state.repo = repo
    app.state.media = media
    app.state.classifier = classifier
    app.state.similarity = similarity
    app.state.dedup = dedup

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _raise_for_agent_error(resp: httpx.Response) -> None:
        if resp.is_success:
            return
        detail = f"Camera Agent hiba ({resp.status_code})"
        try:
            payload = resp.json()
            if isinstance(payload, dict) and payload.get("detail"):
                detail = str(payload["detail"])
        except Exception:
            pass
        raise HTTPException(status_code=resp.status_code, detail=detail)

    async def _proxy_json(
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> Any:
        client = _get_client()
        try:
            resp = await client.request(method, path, json=json_body, timeout=timeout)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"A kamera ügynök nem elérhető: {exc}",
            ) from exc
        _raise_for_agent_error(resp)
        return resp.json()

    async def _proxy_upload(
        path: str,
        upload: UploadFile,
        params: dict[str, Any] | None = None,
    ) -> Any:
        content = await upload.read()
        files = {
            "file": (
                upload.filename or "upload.jpg",
                content,
                upload.content_type or "image/jpeg",
            )
        }
        client = _get_client()
        try:
            resp = await client.post(path, files=files, params=params, timeout=60.0)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"A kamera ügynök nem elérhető: {exc}",
            ) from exc
        _raise_for_agent_error(resp)
        return resp.json()

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__}

    # ------------------------------------------------------------------
    # Scanner proxy endpoints
    # ------------------------------------------------------------------

    @app.get("/api/scanner/status")
    async def scanner_status() -> dict[str, Any]:
        client = _get_client()
        try:
            resp = await client.get("/health", timeout=3.0)
            if not resp.is_success:
                return {"online": False, "camera_open": False, "calibrated": False, "has_empty_mat_reference": False}
            data = resp.json()
            data["online"] = True
            return data
        except httpx.HTTPError:
            return {
                "online": False,
                "camera_open": False,
                "calibrated": False,
                "has_empty_mat_reference": False,
            }

    @app.post("/api/scanner/camera/open")
    async def scanner_camera_open(request: Request) -> Any:
        body: dict[str, Any] | None = None
        raw = await request.body()
        if raw:
            body = json.loads(raw)
        return await _proxy_json("POST", "/camera/open", json_body=body or {}, timeout=15.0)

    @app.post("/api/scanner/camera/close")
    async def scanner_camera_close() -> Any:
        return await _proxy_json("POST", "/camera/close", timeout=10.0)

    @app.post("/api/scanner/camera/exposure")
    async def scanner_camera_exposure(request: Request) -> Any:
        body: dict[str, Any] = {}
        raw = await request.body()
        if raw:
            body = json.loads(raw)
        return await _proxy_json("POST", "/camera/exposure", json_body=body, timeout=10.0)

    @app.get("/api/scanner/live")
    async def scanner_live() -> dict[str, Any]:
        client = _get_client()
        try:
            resp = await client.get("/live", timeout=2.5)
            if not resp.is_success:
                return {
                    "active": False,
                    "detected": False,
                    "stable": False,
                    "stability_score": 0.0,
                    "confidence": 0.0,
                    "latency_ms": 0.0,
                }
            return resp.json()
        except httpx.HTTPError:
            return {
                "active": False,
                "detected": False,
                "stable": False,
                "stability_score": 0.0,
                "confidence": 0.0,
                "latency_ms": 0.0,
            }

    @app.get("/api/scanner/stream")
    async def scanner_stream(
        request: Request,
        view: str = "full",
        cid: str | None = None,
    ) -> StreamingResponse:
        if view not in {"full", "mat", "overlay", "crop"}:
            raise HTTPException(
                status_code=400,
                detail="Érvénytelen view paraméter ('full', 'mat', 'overlay' vagy 'crop').",
            )
        client = _get_client()
        stream_params: dict[str, str] = {"view": view}
        if cid:
            stream_params["cid"] = cid

        async def _iter_chunks() -> AsyncIterator[bytes]:
            try:
                async with client.stream(
                    "GET",
                    "/stream",
                    params=stream_params,
                    timeout=httpx.Timeout(connect=5.0, read=8.0, write=5.0, pool=5.0),
                ) as resp:
                    if not resp.is_success:
                        return
                    async for chunk in resp.aiter_bytes():
                        if await request.is_disconnected():
                            break
                        yield chunk
            except httpx.HTTPError:
                return

        return StreamingResponse(
            _iter_chunks(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/scanner/calibrate")
    async def scanner_calibrate() -> Any:
        return await _proxy_json("POST", "/calibrate", timeout=25.0)

    @app.post("/api/scanner/calibrate/upload")
    async def scanner_calibrate_upload(file: UploadFile = File(...)) -> Any:
        return await _proxy_upload("/calibrate/upload", file)

    @app.post("/api/scanner/reference")
    async def scanner_reference() -> Any:
        return await _proxy_json("POST", "/reference", timeout=25.0)

    @app.post("/api/scanner/reference/upload")
    async def scanner_reference_upload(file: UploadFile = File(...)) -> Any:
        return await _proxy_upload("/reference/upload", file)

    def _enrich_capture_payload(data: dict[str, Any]) -> dict[str, Any]:
        cls_data = data.get("classification")
        if isinstance(cls_data, dict):
            data["classification"] = similarity.enrich_classification(
                cls_data,
                shape=str(data.get("shape", "szögletes")),
                strip_embedding=True,
            )
        return data

    async def _attach_duplicates_from_agent(data: dict[str, Any]) -> dict[str, Any]:
        data["duplicates"] = []
        capture_id = data.get("capture_id")
        if not capture_id:
            return data
        try:
            client = _get_client()
            crop_resp = await client.get(f"/captures/{capture_id}/cropped", timeout=15.0)
            if not crop_resp.is_success:
                return data
            crop_img = cv2.imdecode(np.frombuffer(crop_resp.content, np.uint8), cv2.IMREAD_COLOR)
            if crop_img is None:
                return data
            data["duplicates"] = dedup.find_duplicates(
                crop_img,
                shape=str(data.get("shape", "szögletes")),
                folded_width_cm=data.get("folded_width_cm"),
                folded_height_cm=data.get("folded_height_cm"),
            )
        except Exception:
            pass
        return data

    @app.post("/api/scanner/capture")
    async def scanner_capture(request: Request) -> Any:
        body: dict[str, Any] | None = None
        raw = await request.body()
        if raw:
            body = json.loads(raw)
        data = await _proxy_json("POST", "/capture", json_body=body or {}, timeout=25.0)
        data = _enrich_capture_payload(data)
        return await _attach_duplicates_from_agent(data)

    @app.post("/api/scanner/capture/upload")
    async def scanner_capture_upload(
        file: UploadFile = File(...),
        padding_mm: float = 2.0,
        fold_divisor: float = DEFAULT_FOLD_DIVISOR,
        save_raw: bool = True,
    ) -> Any:
        data = await _proxy_upload(
            "/capture/upload",
            file,
            params={
                "padding_mm": padding_mm,
                "fold_divisor": fold_divisor,
                "save_raw": str(save_raw).lower(),
            },
        )
        data = _enrich_capture_payload(data)
        return await _attach_duplicates_from_agent(data)

    @app.post("/api/scanner/captures/{capture_id}/rotate")
    async def scanner_capture_rotate(capture_id: str, request: Request) -> Any:
        body: dict[str, Any] | None = None
        raw = await request.body()
        if raw:
            body = json.loads(raw)
        return await _proxy_json(
            "POST", f"/captures/{capture_id}/rotate", json_body=body or {}
        )

    @app.post("/api/scanner/captures/{capture_id}/recrop")
    async def scanner_capture_recrop(capture_id: str, request: Request) -> Any:
        body = await request.json()
        data = await _proxy_json(
            "POST", f"/captures/{capture_id}/recrop", json_body=body, timeout=30.0
        )
        data = _enrich_capture_payload(data)
        return await _attach_duplicates_from_agent(data)

    @app.get("/api/scanner/captures/{capture_id}/compare/{napkin_id}")
    async def scanner_capture_compare(capture_id: str, napkin_id: int) -> dict[str, Any]:
        existing = repo.get_napkin(napkin_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="A szalvéta nem található.")

        client = _get_client()
        try:
            crop_resp = await client.get(f"/captures/{capture_id}/cropped", timeout=20.0)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=503, detail=f"A kamera ügynök nem elérhető: {exc}"
            ) from exc
        _raise_for_agent_error(crop_resp)

        new_img = cv2.imdecode(np.frombuffer(crop_resp.content, np.uint8), cv2.IMREAD_COLOR)
        if new_img is None:
            raise HTTPException(status_code=400, detail="Az új kép nem olvasható.")

        try:
            existing_path = media.resolve_path(existing["cropped_path"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        existing_img = cv2.imread(str(existing_path), cv2.IMREAD_COLOR)
        if existing_img is None:
            raise HTTPException(status_code=404, detail="A meglévő szalvétakép nem olvasható.")

        sift_info = compute_sift_comparison(new_img, existing_img)
        similarity = round(
            structural_similarity_4rot(
                new_img,
                existing_img,
                shape=str(existing.get("shape", "szögletes")),
            ),
            3,
        )
        return {
            "capture_id": capture_id,
            "napkin_id": napkin_id,
            "similarity": similarity,
            **sift_info,
        }

    @app.get("/api/scanner/captures/{capture_id}/{variant}")
    async def scanner_capture_image(capture_id: str, variant: str) -> Response:
        if variant not in {"cropped", "mat", "overlay", "raw"}:
            raise HTTPException(status_code=400, detail="Érvénytelen képtípus.")
        client = _get_client()
        try:
            resp = await client.get(f"/captures/{capture_id}/{variant}", timeout=20.0)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=503, detail=f"A kamera ügynök nem elérhető: {exc}"
            ) from exc
        _raise_for_agent_error(resp)
        return Response(
            content=resp.content,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/scanner/commit", status_code=201)
    async def scanner_commit(body: CommitScanRequest) -> dict[str, Any]:
        client = _get_client()
        try:
            crop_resp = await client.get(f"/captures/{body.capture_id}/cropped", timeout=20.0)
            _raise_for_agent_error(crop_resp)

            mat_bytes: bytes | None = None
            mat_resp = await client.get(f"/captures/{body.capture_id}/mat", timeout=20.0)
            if mat_resp.is_success:
                mat_bytes = mat_resp.content

            raw_bytes: bytes | None = None
            if body.save_raw:
                raw_resp = await client.get(f"/captures/{body.capture_id}/raw", timeout=20.0)
                if raw_resp.is_success:
                    raw_bytes = raw_resp.content
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=503, detail=f"A kamera ügynök nem elérhető: {exc}"
            ) from exc

        paths = media.save_napkin_media(
            cropped_bytes=crop_resp.content,
            mat_bytes=mat_bytes,
            raw_bytes=raw_bytes,
        )
        auto_tag_keys = {normalize_tag_key(t) for t in body.auto_tags if t.strip()}
        napkin = repo.create_napkin(
            name=body.name,
            notes=body.notes,
            width_mm=body.width_mm,
            height_mm=body.height_mm,
            size_category=body.size_category,
            shape=body.shape,
            material=body.material,
            symmetry=body.symmetry,
            border_code=body.border_code,
            rotation_deg=body.rotation_deg,
            box_code=body.box_code,
            tags=body.tags,
            auto_tags=auto_tag_keys or None,
            cropped_path=str(paths["cropped_path"]),
            thumbnail_path=str(paths["thumbnail_path"]),
            mat_path=paths["mat_path"],
            raw_path=paths["raw_path"],
            quad_norm=body.quad_norm,
            px_per_mm=body.px_per_mm,
        )
        # Index visual embedding & perceptual hashes immediately.
        crop_img = cv2.imdecode(np.frombuffer(crop_resp.content, np.uint8), cv2.IMREAD_COLOR)
        if crop_img is not None:
            similarity.index_napkin_image(napkin["id"], crop_img, shape=body.shape)
            dedup.index_napkin_image(napkin["id"], crop_img, shape=body.shape)
        return napkin

    # ------------------------------------------------------------------
    # Media serving
    # ------------------------------------------------------------------

    @app.get("/api/media/{rel_path:path}")
    def api_media(rel_path: str) -> FileResponse:
        try:
            full_path = media.resolve_path(rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not full_path.is_file():
            raise HTTPException(status_code=404, detail="A kép nem található.")
        return FileResponse(full_path, media_type="image/jpeg")

    # ------------------------------------------------------------------
    # Napkins CRUD & recrop
    # ------------------------------------------------------------------

    @app.get("/api/napkins")
    def api_list_napkins(
        q: str | None = None,
        tags: list[str] | None = Query(default=None),
        tag_mode: str = "and",
        size_category: str | None = None,
        material: str | None = None,
        symmetry: str | None = None,
        border_code: str | None = None,
        box_code: str | None = None,
        status: str | None = None,
        min_size_cm: float | None = None,
        max_size_cm: float | None = None,
        sort: str = "newest",
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        return repo.search_napkins(
            q=q,
            tags=tags,
            tag_mode=tag_mode,
            size_category=size_category,
            material=material,
            symmetry=symmetry,
            border_code=border_code,
            box_code=box_code,
            status=status,
            min_size_cm=min_size_cm,
            max_size_cm=max_size_cm,
            sort=sort,
            limit=limit,
            offset=offset,
        )

    @app.get("/api/napkins/{napkin_id}")
    def api_get_napkin(napkin_id: int) -> dict[str, Any]:
        item = repo.get_napkin(napkin_id)
        if item is None:
            raise HTTPException(status_code=404, detail="A szalvéta nem található.")
        return item

    @app.patch("/api/napkins/{napkin_id}")
    def api_update_napkin(napkin_id: int, body: NapkinUpdateRequest) -> dict[str, Any]:
        payload = body.model_dump(exclude_unset=True)
        note = str(payload.pop("box_event_note", ""))
        tags = payload.pop("tags", None)
        auto_tags_raw = payload.pop("auto_tags", None)
        auto_tag_keys = (
            {normalize_tag_key(t) for t in auto_tags_raw if t.strip()}
            if auto_tags_raw is not None
            else None
        )
        item = repo.update_napkin(
            napkin_id,
            box_event_note=note,
            tags=tags,
            auto_tags=auto_tag_keys,
            **payload,
        )
        if item is None:
            raise HTTPException(status_code=404, detail="A szalvéta nem található.")
        similarity.invalidate()
        dedup.invalidate()
        return item

    @app.delete("/api/napkins/{napkin_id}")
    def api_delete_napkin(napkin_id: int) -> dict[str, Any]:
        paths = repo.delete_napkin(napkin_id)
        if paths is None:
            raise HTTPException(status_code=404, detail="A szalvéta nem található.")
        similarity.invalidate()
        dedup.invalidate()
        media.delete_paths(paths)
        return {"deleted": True, "id": napkin_id}

    @app.post("/api/napkins/check-duplicate")
    async def api_check_duplicate(
        file: UploadFile = File(...),
        shape: str = "szögletes",
    ) -> dict[str, Any]:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Üres kép érkezett.")
        img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Érvénytelen képformátum.")
        matches = dedup.find_duplicates(img, shape=shape)
        return {"duplicates": matches}

    @app.post("/api/napkins/classify-bulk")
    def api_classify_bulk(body: BulkClassifyRequest) -> dict[str, int]:
        similarity.backfill_missing(limit=200)
        if body.ids:
            targets = [n for nid in body.ids if (n := repo.get_napkin(nid)) is not None]
        else:
            targets = repo.search_napkins(limit=200)["items"]

        if body.only_untagged:
            targets = [n for n in targets if not n.get("tag_names")]

        processed = 0
        updated = 0
        tags_added = 0

        for napkin in targets:
            nid = int(napkin["id"])
            shape_str = str(napkin.get("shape", "szögletes"))
            try:
                crop_path = media.resolve_path(napkin["cropped_path"])
            except ValueError:
                continue
            crop_img = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
            if crop_img is None:
                continue

            processed += 1
            raw_cls = classifier.classify(crop_img, shape=shape_str)
            if raw_cls.embedding:
                repo.upsert_embedding(nid, raw_cls.embedding)
                similarity.invalidate()
            enriched = similarity.enrich_classification(
                raw_cls.to_dict(include_embedding=True),
                shape=shape_str,
                exclude_napkin_id=nid,
                strip_embedding=True,
            )

            existing_tags = list(napkin.get("tag_names", []))
            existing_keys = {normalize_tag_key(t) for t in existing_tags}
            new_auto_keys = {
                normalize_tag_key(t["display_name"])
                for t in napkin.get("tags", [])
                if t.get("source") == "auto"
            }
            added_here = 0
            for st in enriched.get("suggested_tags", []):
                if float(st["confidence"]) >= body.min_confidence:
                    k = normalize_tag_key(str(st["name"]))
                    if k and k not in existing_keys:
                        existing_tags.append(str(st["name"]))
                        existing_keys.add(k)
                        new_auto_keys.add(k)
                        added_here += 1

            updates: dict[str, Any] = {}
            if body.apply_matrix and shape_str != "figurás":
                if not napkin.get("symmetry") and enriched.get("symmetry"):
                    updates["symmetry"] = str(enriched["symmetry"])
                if not napkin.get("border_code") and enriched.get("border_code"):
                    updates["border_code"] = str(enriched["border_code"])
            if body.apply_material and enriched.get("material"):
                if float(enriched.get("material_confidence", 0.0)) >= 0.70:
                    updates["material"] = str(enriched["material"])

            if added_here > 0 or updates:
                repo.update_napkin(
                    nid,
                    tags=existing_tags if added_here > 0 else None,
                    auto_tags=new_auto_keys if added_here > 0 else None,
                    **updates,
                )
                updated += 1
                tags_added += added_here

        similarity.invalidate()
        return {"processed": processed, "updated": updated, "tags_added": tags_added}

    @app.post("/api/napkins/{napkin_id}/classify")
    def api_classify_napkin(napkin_id: int, apply: bool = False) -> dict[str, Any]:
        existing = repo.get_napkin(napkin_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="A szalvéta nem található.")
        try:
            crop_path = media.resolve_path(existing["cropped_path"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        crop_img = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
        if crop_img is None:
            raise HTTPException(status_code=404, detail="A kivágott kép nem olvasható.")

        shape_str = str(existing.get("shape", "szögletes"))
        raw_cls = classifier.classify(crop_img, shape=shape_str)
        if raw_cls.embedding:
            repo.upsert_embedding(napkin_id, raw_cls.embedding)
            similarity.invalidate()
        enriched = similarity.enrich_classification(
            raw_cls.to_dict(include_embedding=True),
            shape=shape_str,
            exclude_napkin_id=napkin_id,
            strip_embedding=True,
        )

        result_napkin = existing
        if apply:
            merged_tags = list(existing.get("tag_names", []))
            merged_keys = {normalize_tag_key(t) for t in merged_tags}
            auto_keys = {
                normalize_tag_key(t["display_name"])
                for t in existing.get("tags", [])
                if t.get("source") == "auto"
            }
            for st in enriched.get("suggested_tags", []):
                if float(st["confidence"]) >= 0.72:
                    k = normalize_tag_key(str(st["name"]))
                    if k and k not in merged_keys:
                        merged_tags.append(str(st["name"]))
                        merged_keys.add(k)
                        auto_keys.add(k)
            updates: dict[str, Any] = {}
            if shape_str != "figurás":
                if not existing.get("symmetry") and enriched.get("symmetry"):
                    updates["symmetry"] = str(enriched["symmetry"])
                if not existing.get("border_code") and enriched.get("border_code"):
                    updates["border_code"] = str(enriched["border_code"])
            updated = repo.update_napkin(
                napkin_id,
                tags=merged_tags,
                auto_tags=auto_keys,
                **updates,
            )
            if updated is not None:
                result_napkin = updated

        return {"classification": enriched, "napkin": result_napkin}

    @app.post("/api/napkins/{napkin_id}/recrop")
    def api_recrop_napkin(napkin_id: int, body: NapkinRecropRequest) -> dict[str, Any]:
        existing = repo.get_napkin(napkin_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="A szalvéta nem található.")
        mat_rel = existing.get("mat_path")
        if not mat_rel:
            raise HTTPException(
                status_code=400, detail="Ehhez a szalvétához nincs eltárolt filc kép."
            )
        rot = body.rotation_deg % 360
        if rot not in {0, 90, 180, 270}:
            raise HTTPException(
                status_code=400, detail="A forgatás csak 0, 90, 180 vagy 270 fok lehet."
            )

        mat_path = media.resolve_path(mat_rel)
        mat_img = cv2.imread(str(mat_path), cv2.IMREAD_COLOR)
        if mat_img is None:
            raise HTTPException(status_code=404, detail="A filc kép nem olvasható.")

        mat_h, mat_w = mat_img.shape[:2]
        clamped_norm = [
            [float(np.clip(p[0], 0.0, 1.0)), float(np.clip(p[1], 0.0, 1.0))]
            for p in body.quad_norm
        ]
        quad_px = np.array(
            [[p[0] * mat_w, p[1] * mat_h] for p in clamped_norm],
            dtype=np.float32,
        )
        ordered_px = order_quad_points(quad_px)
        ordered_norm = [
            [round(float(p[0] / max(mat_w, 1)), 6), round(float(p[1] / max(mat_h, 1)), 6)]
            for p in ordered_px
        ]

        w_top = float(np.linalg.norm(ordered_px[1] - ordered_px[0]))
        w_bot = float(np.linalg.norm(ordered_px[2] - ordered_px[3]))
        h_left = float(np.linalg.norm(ordered_px[3] - ordered_px[0]))
        h_right = float(np.linalg.norm(ordered_px[2] - ordered_px[1]))
        out_w = max(16, int(round(0.5 * (w_top + w_bot))))
        out_h = max(16, int(round(0.5 * (h_left + h_right))))

        dst = np.array(
            [[0.0, 0.0], [out_w - 1.0, 0.0], [out_w - 1.0, out_h - 1.0], [0.0, out_h - 1.0]],
            dtype=np.float32,
        )
        transform = cv2.getPerspectiveTransform(ordered_px, dst)
        warped = cv2.warpPerspective(
            mat_img,
            transform,
            (out_w, out_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if rot == 90:
            warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 180:
            warped = cv2.rotate(warped, cv2.ROTATE_180)
        elif rot == 270:
            warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)

        media.overwrite_cropped_and_thumbnail(
            existing["cropped_path"], existing["thumbnail_path"], warped
        )

        updates: dict[str, Any] = {
            "quad_norm_json": json.dumps(ordered_norm),
            "rotation_deg": rot,
        }
        px_per_mm = existing.get("px_per_mm")
        if px_per_mm and float(px_per_mm) > 0:
            unfolded_w = out_w / float(px_per_mm)
            unfolded_h = out_h / float(px_per_mm)
            if rot in {90, 270}:
                unfolded_w, unfolded_h = unfolded_h, unfolded_w
            folded_w = unfolded_w / body.fold_divisor
            folded_h = unfolded_h / body.fold_divisor
            updates["width_mm"] = round(folded_w, 2)
            updates["height_mm"] = round(folded_h, 2)
            try:
                shape = NapkinShape(str(existing.get("shape", "szögletes")))
                updates["size_category"] = classify_size_category(folded_w, folded_h, shape).value
            except ValueError:
                pass

        updated = repo.update_napkin(napkin_id, **updates)
        assert updated is not None
        similarity.index_napkin_image(napkin_id, warped, shape=str(existing.get("shape", "szögletes")))
        dedup.index_napkin_image(napkin_id, warped, shape=str(existing.get("shape", "szögletes")))
        return updated

    # ------------------------------------------------------------------
    # Tags
    # ------------------------------------------------------------------

    @app.get("/api/tags")
    def api_list_tags(q: str | None = None, quick_limit: int = 6) -> dict[str, Any]:
        return repo.list_tags(q=q, quick_limit=quick_limit)

    @app.post("/api/tags", status_code=201)
    def api_create_tag(body: TagCreateRequest) -> dict[str, Any]:
        try:
            return repo.ensure_tag(body.display_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/tags/{tag_id}")
    def api_rename_tag(tag_id: int, body: TagCreateRequest) -> dict[str, Any]:
        try:
            updated = repo.rename_tag(tag_id, body.display_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail="A címke nem található.")
        return updated

    @app.delete("/api/tags/{tag_id}")
    def api_delete_tag(tag_id: int) -> dict[str, Any]:
        if not repo.delete_tag(tag_id):
            raise HTTPException(status_code=404, detail="A címke nem található.")
        return {"deleted": True, "id": tag_id}

    # ------------------------------------------------------------------
    # Boxes & Excel import
    # ------------------------------------------------------------------

    @app.get("/api/boxes/suggest")
    def api_suggest_boxes(
        size_category: str = "",
        material: str = "",
        symmetry: str = "",
        border_code: str = "",
        tags: list[str] | None = Query(default=None),
        limit: int = 5,
    ) -> dict[str, Any]:
        items = repo.suggest_boxes(
            size_category=size_category,
            material=material,
            symmetry=symmetry,
            border_code=border_code,
            tags=tags,
            limit=limit,
        )
        return {"items": items}

    @app.get("/api/boxes")
    def api_list_boxes(
        q: str | None = None,
        shelf_side: str | None = None,
        size_category: str | None = None,
        material: str | None = None,
        symmetry: str | None = None,
        border_code: str | None = None,
        themes: str | None = None,
    ) -> dict[str, Any]:
        return {
            "items": repo.list_boxes(
                q=q,
                shelf_side=shelf_side,
                size_category=size_category,
                material=material,
                symmetry=symmetry,
                border_code=border_code,
                themes=themes,
            ),
            "last_used_box_code": repo.get_last_used_box_code(),
        }

    @app.post("/api/boxes", status_code=201)
    def api_create_box(body: BoxUpsertRequest) -> dict[str, Any]:
        try:
            return repo.upsert_box(**body.model_dump(), create_only=True)
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/boxes/{code}/summary")
    def api_box_summary(code: str) -> dict[str, Any]:
        summary = repo.get_box_summary(code)
        if summary is None:
            raise HTTPException(status_code=404, detail="A doboz nem található.")
        return summary

    @app.put("/api/boxes/{code}")
    def api_update_box(code: str, body: BoxUpsertRequest) -> dict[str, Any]:
        data = body.model_dump(exclude_unset=True)
        data["code"] = code
        try:
            return repo.upsert_box(**data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/boxes/import-excel")
    async def api_import_boxes_excel(file: UploadFile = File(...)) -> dict[str, int]:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Üres Excel fájl érkezett.")
        try:
            return import_boxes_from_excel(content, repo)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Nem sikerült beolvasni az Excel fájlt: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Export & Backup
    # ------------------------------------------------------------------

    @app.get("/api/export/zip")
    def api_export_zip_get(
        ids: list[int] | None = Query(default=None),
        q: str | None = None,
        tags: list[str] | None = Query(default=None),
        tag_mode: str = "and",
        size_category: str | None = None,
        material: str | None = None,
        symmetry: str | None = None,
        border_code: str | None = None,
        box_code: str | None = None,
        status: str | None = None,
    ) -> Response:
        if ids:
            selected = [n for nid in ids if (n := repo.get_napkin(nid)) is not None]
        else:
            selected = repo.search_napkins(
                q=q,
                tags=tags,
                tag_mode=tag_mode,
                size_category=size_category,
                material=material,
                symmetry=symmetry,
                border_code=border_code,
                box_code=box_code,
                status=status,
                limit=500,
            )["items"]
        payload = export_napkins_zip(selected, media)
        return Response(
            content=payload,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="szalvetatar_export.zip"'},
        )

    @app.post("/api/export/zip")
    def api_export_zip_post(body: ExportZipRequest) -> Response:
        if body.ids:
            selected = [n for nid in body.ids if (n := repo.get_napkin(nid)) is not None]
        else:
            selected = repo.search_napkins(limit=500)["items"]
        payload = export_napkins_zip(selected, media)
        return Response(
            content=payload,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="szalvetatar_export.zip"'},
        )

    @app.get("/api/export/backup")
    def api_export_backup(background_tasks: BackgroundTasks) -> FileResponse:
        tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()
        create_full_backup_zip(db, media, tmp_path)
        background_tasks.add_task(_delete_file_safe, tmp_path)
        return FileResponse(
            tmp_path,
            media_type="application/zip",
            filename="szalvetatar_backup.zip",
        )

    # ------------------------------------------------------------------
    # Static SPA serving (when frontend/dist is built)
    # ------------------------------------------------------------------

    index_html = resolved_static / "index.html"
    if resolved_static.is_dir() and index_html.is_file():
        assets_dir = resolved_static / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Ismeretlen API végpont.")
            if full_path:
                candidate = (resolved_static / full_path).resolve()
                if candidate.is_relative_to(resolved_static.resolve()) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(index_html)

    return app
