from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
import numpy as np

from szalvetatar import __version__
from szalvetatar.agent.manager import VALID_STREAM_VIEWS, AgentManager
from szalvetatar.agent.schemas import (
    CalibrationResponse,
    CameraExposureRequest,
    CameraOpenRequest,
    CaptureRequest,
    CaptureResponse,
    ClassificationSchema,
    HealthResponse,
    LiveStatusResponse,
    RecropRequest,
    ReferenceResponse,
    RotateRequest,
    RotateResponse,
)
from szalvetatar.camera.service import CameraError
from szalvetatar.vision.charuco import VisionError


async def _decode_uploaded_image(upload: UploadFile) -> np.ndarray:
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail="Üres képfájl érkezett.")
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Nem sikerült dekódolni a feltöltött képet.")
    return image


def create_app(manager: AgentManager | None = None) -> FastAPI:
    agent = manager if manager is not None else AgentManager()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            agent.close_camera()

    app = FastAPI(
        title="SzalvétaTár Camera Agent",
        version=__version__,
        description="Kamera-vezérlés, MJPEG élőkép és ChArUco/szalvéta képfeldolgozás.",
        lifespan=lifespan,
    )
    app.state.manager = agent

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        return agent.health()

    @app.post("/camera/open", response_model=HealthResponse)
    def post_camera_open(body: CameraOpenRequest | None = None) -> HealthResponse:
        req = body or CameraOpenRequest()
        try:
            return agent.open_camera(
                camera_index=req.camera_index,
                width=req.width,
                height=req.height,
                fps=req.fps,
            )
        except CameraError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/camera/close", response_model=HealthResponse)
    def post_camera_close() -> HealthResponse:
        return agent.close_camera()

    @app.post("/camera/exposure", response_model=HealthResponse)
    def post_camera_exposure(body: CameraExposureRequest) -> HealthResponse:
        try:
            return agent.configure_exposure(
                auto=body.auto,
                exposure=body.exposure,
                step=body.step,
            )
        except CameraError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/live", response_model=LiveStatusResponse)
    def get_live_status() -> LiveStatusResponse:
        return agent.live_status()

    @app.get("/stream")
    async def get_stream(
        request: Request,
        view: str = "full",
        cid: str | None = None,
    ) -> StreamingResponse:
        if view not in VALID_STREAM_VIEWS:
            raise HTTPException(
                status_code=400,
                detail="Érvénytelen view paraméter (engedélyezett: 'full', 'mat', 'overlay', 'crop').",
            )
        if not agent.health().camera_open:
            raise HTTPException(status_code=503, detail="A kamera nincs megnyitva.")

        async def _stream_frames() -> AsyncIterator[bytes]:
            epoch, token = agent.register_stream(view, cid)
            try:
                last_seq = -1
                sent_first = False
                while agent.is_stream_current(cid, epoch, token):
                    if await request.is_disconnected():
                        break
                    chunk, last_seq, sent_first = await asyncio.to_thread(
                        agent.wait_next_mjpeg_chunk,
                        view,
                        last_seq,
                        sent_first,
                        0.4,
                    )
                    if chunk is not None:
                        yield chunk
            finally:
                agent.remove_stream_subscriber(view)

        return StreamingResponse(
            _stream_frames(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/calibrate", response_model=CalibrationResponse)
    def post_calibrate() -> CalibrationResponse:
        try:
            return agent.calibrate_from_camera()
        except CameraError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except VisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/calibrate/upload", response_model=CalibrationResponse)
    async def post_calibrate_upload(file: UploadFile = File(...)) -> CalibrationResponse:
        image = await _decode_uploaded_image(file)
        try:
            return agent.calibrate_from_image(image)
        except VisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/reference", response_model=ReferenceResponse)
    def post_reference() -> ReferenceResponse:
        try:
            return agent.capture_empty_mat_from_camera()
        except CameraError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except VisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/reference/upload", response_model=ReferenceResponse)
    async def post_reference_upload(file: UploadFile = File(...)) -> ReferenceResponse:
        image = await _decode_uploaded_image(file)
        try:
            return agent.set_empty_mat_from_image(image)
        except VisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/capture", response_model=CaptureResponse)
    def post_capture(body: CaptureRequest | None = None) -> CaptureResponse:
        req = body or CaptureRequest()
        try:
            return agent.scan_from_camera(
                padding_mm=req.padding_mm,
                fold_divisor=req.fold_divisor,
                save_raw=req.save_raw,
            )
        except CameraError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except VisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/capture/upload", response_model=CaptureResponse)
    async def post_capture_upload(
        file: UploadFile = File(...),
        padding_mm: float = 2.0,
        fold_divisor: float = 2.0,
        save_raw: bool = False,
    ) -> CaptureResponse:
        image = await _decode_uploaded_image(file)
        try:
            return agent.scan_from_image(
                image,
                padding_mm=padding_mm,
                fold_divisor=fold_divisor,
                save_raw=save_raw,
            )
        except VisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/classify/upload", response_model=ClassificationSchema)
    async def post_classify_upload(
        file: UploadFile = File(...),
        shape: str = "szögletes",
    ) -> ClassificationSchema:
        image = await _decode_uploaded_image(file)
        return agent.classify_image(image, shape=shape)

    @app.post("/captures/{capture_id}/recrop", response_model=CaptureResponse)
    def post_capture_recrop(
        capture_id: str,
        body: RecropRequest,
    ) -> CaptureResponse:
        try:
            return agent.recrop_capture(
                capture_id=capture_id,
                quad_norm=body.quad_norm,
                rotation_deg=body.rotation_deg,
                fold_divisor=body.fold_divisor,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except VisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/captures/{capture_id}/rotate", response_model=RotateResponse)
    def post_capture_rotate(
        capture_id: str,
        body: RotateRequest | None = None,
    ) -> RotateResponse:
        req = body or RotateRequest()
        try:
            return agent.rotate_capture(capture_id, clockwise=req.clockwise)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except VisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/captures/{capture_id}")
    def delete_capture(capture_id: str) -> dict[str, bool]:
        try:
            deleted = agent.delete_capture(capture_id)
        except VisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="A felvétel nem található.")
        return {"deleted": True}

    @app.get("/captures/{capture_id}/{variant}")
    def get_capture_image(capture_id: str, variant: str) -> FileResponse:
        try:
            path = agent.get_capture_image_path(capture_id, variant)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except VisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return FileResponse(path, media_type="image/jpeg")

    return app
