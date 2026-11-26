"""Initialize the validation service and expose its HTTP endpoints."""
import asyncio
import os
import traceback
from contextlib import asynccontextmanager
from typing import Dict, Any, List
import uuid
import time

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel
import logging

from src.config.config import Config
from src.config.hot_reload import ConfigHotReload
from src.validation_service import InvalidImageError, ValidationService
from src.storage.artifact_storage import ArtifactStorage
from src.api.schemas import ValidationRequest, BatchValidationRequest, BatchValidationResponse
from src.models.models import ValidationError, ValidationResponse
from src.error_handler import ErrorHandler


def create_app(config: Config) -> FastAPI:
    """Build the FastAPI app and register its validation routes."""
    
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        artifacts = None
        if config.features.artifacts_enabled:
            artifacts = ArtifactStorage(
                storage_path=config.artifacts.storage_path,
                ttl_days=config.artifacts.ttl_days,
            )
        
        service = ValidationService(config, artifacts=artifacts)
        
        app.state.validation_service = service

        if not config.hot_reload_enabled:
            yield
            return

        stop = asyncio.Event()

        def publish(updated: ValidationService) -> None:
            app.state.validation_service = updated

        watcher = ConfigHotReload(service)
        reload_task = asyncio.create_task(watcher.watch(stop, publish))
        try:
            yield
        finally:
            stop.set()
            await reload_task

    app = FastAPI(
        title="Image Validation API",
        description="API для валидации изображений с использованием компьютерного зрения",
        version="1.0.0",
        lifespan=lifespan
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    logger = logging.getLogger(__name__)

    request_error_response = {422: {"model": ValidationError}}
    upload_error_responses = {400: {"model": ValidationError}, **request_error_response}

    def invalid_image_response(trace_id: str) -> JSONResponse:
        error_response = ErrorHandler.create_error_response(
            error_code="INVALID_IMAGE",
            message="Unable to decode image",
            trace_id=trace_id,
        )
        return JSONResponse(status_code=400, content=error_response.model_dump(mode="json"))
    
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        """Format request validation errors for API clients."""
        trace_id = str(uuid.uuid4())
        validation_errors = [
            {"loc": error["loc"], "type": error["type"], "msg": error["msg"]}
            for error in exc.errors()
        ]
        logger.warning("Validation error [%s]: %s", trace_id, validation_errors)
        
        error_response = ErrorHandler.create_error_response(
            error_code='INVALID_IMAGE',
            message="Invalid request parameters",
            details={'validation_errors': validation_errors},
            trace_id=trace_id
        )
        
        return JSONResponse(
            status_code=422,
            content=error_response.model_dump(mode="json")
        )
    
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        """Format HTTP exceptions using the API error structure."""
        trace_id = str(uuid.uuid4())
        logger.warning(f"HTTP error [{trace_id}]: {exc.status_code} - {exc.detail}")
        
        error_response = ErrorHandler.create_error_response(
            error_code='PROCESSING_ERROR',
            message=str(exc.detail),
            details={'status_code': exc.status_code},
            trace_id=trace_id
        )
        
        return JSONResponse(
            status_code=exc.status_code,
            content=error_response.model_dump()
        )
    
    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        """Log unexpected errors and return a generic API error."""
        trace_id = str(uuid.uuid4())
        
        logger.error(f"Unhandled exception [{trace_id}]: {str(exc)}", exc_info=True)
        
        # Expose tracebacks only when debugging is enabled.
        debug_mode = config.debug
        
        details = {}
        if debug_mode:
            details["traceback"] = traceback.format_exc()
        
        error_response = ErrorHandler.create_error_response(
            error_code='INTERNAL_SERVER_ERROR',
            message="An unexpected error occurred",
            details=details,
            trace_id=trace_id
        )
        
        return JSONResponse(
            status_code=500,
            content=error_response.model_dump()
        )
    
    @app.get("/health")
    async def health_check():
        """Report service health and readiness."""
        try:
            service = app.state.validation_service
            
            health_info = {
                "status": "unknown",
                "service": "Image Validation Service",
                "version": "1.0.0",
                "timestamp": "unknown",
                "features": {
                    "background_validation": True,
                    "contrast_validation": True,
                    "glare_shadows_validation": True,
                    "occlusion_validation": True,
                    "anatomy_validation": True,
                    "batch_validation": True
                },
                "performance": {
                    "recent_avg_time_ms": 0.0,
                    "error_rate": 0.0
                }
            }
            
            return health_info
            
        except Exception as e:
            return JSONResponse(
                status_code=500,
                content={
                    "status": "error",
                    "message": f"Health check failed: {str(e)}",
                    "timestamp": "unknown"
                }
            )
    
    @app.post("/validate", response_model=ValidationResponse, responses=upload_error_responses)
    async def validate_image(
        image: UploadFile = File(...),
        rules: str = Form(None),
        evidence: bool = Form(False)
    ):
        """Validate a single image and report the rule results."""
        try:
            trace_id = str(uuid.uuid4())
            
            image_bytes = await image.read()
            
            service = app.state.validation_service
            
            result = service.validate_image(image_bytes, trace_id)
            
            return JSONResponse(content=result.model_dump())

        except InvalidImageError:
            return invalid_image_response(trace_id)
        except Exception as e:
            error_trace = traceback.format_exc()
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Validation failed",
                    "message": str(e),
                    "trace_id": trace_id if 'trace_id' in locals() else None,
                    "details": error_trace
                }
            )
    
    @app.post("/validate/cascade", response_model=ValidationResponse, responses=upload_error_responses)
    async def validate_image_cascade(
        image: UploadFile = File(...),
        rules: str = Form(None),
        evidence: bool = Form(False)
    ):
        """Validate one image through the configured cascade."""
        try:
            trace_id = str(uuid.uuid4())
            
            image_bytes = await image.read()
            
            service = app.state.validation_service
            
            result = service.validate_image_cascade(image_bytes, trace_id)
            
            return JSONResponse(content=result.model_dump())

        except InvalidImageError:
            return invalid_image_response(trace_id)
        except Exception as e:
            error_trace = traceback.format_exc()
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Cascade validation failed",
                    "message": str(e),
                    "trace_id": trace_id if 'trace_id' in locals() else None,
                    "details": error_trace
                }
            )
    
    @app.post("/validate/batch", response_model=BatchValidationResponse, responses=request_error_response)
    async def validate_batch(
        request: BatchValidationRequest
    ):
        """Validate a batch of encoded images."""
        try:
            batch_trace_id = str(uuid.uuid4())
            
            service = app.state.validation_service
            
            start_time = time.time()
            results = []
            
            for i, image_data in enumerate(request.images):
                try:
                    import base64
                    image_bytes = base64.b64decode(image_data)
                    
                    # Give each image its own trace ID for error reporting.
                    image_trace_id = f"{batch_trace_id}-{i+1}"
                    
                    result = service.validate_image(image_bytes, image_trace_id)
                    results.append(result.model_dump())
                    
                except Exception as e:
                    # Record the failure for this image and continue processing the batch.
                    results.append({
                        "error": "Image processing failed",
                        "message": str(e),
                        "trace_id": f"{batch_trace_id}-{i+1}"
                    })
            
            processing_time = (time.time() - start_time) * 1000
            
            return BatchValidationResponse(
                batch_trace_id=batch_trace_id,
                results=results,
                total_images=len(request.images),
                processing_time_ms=round(processing_time, 2)
            )
            
        except Exception as e:
            error_trace = traceback.format_exc()
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Batch validation failed",
                    "message": str(e),
                    "batch_trace_id": batch_trace_id if 'batch_trace_id' in locals() else None,
                    "details": error_trace
                }
            )
    
    @app.get("/metrics")
    async def get_metrics():
        """Return the current service metrics."""
        try:
            service = app.state.validation_service
            
            metrics = service.get_metrics()
            
            return metrics
            
        except Exception as e:
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Metrics retrieval failed",
                    "message": str(e)
                }
            )
    
    @app.get("/config")
    async def get_config():
        """Return the current service configuration."""
        try:
            # Read settings and checksum from one published version.
            service = app.state.validation_service
            config_dict = {
                "anatomy_strict": service.config.anatomy_strict,
                "hot_reload_enabled": service.config.hot_reload_enabled,
                "ruleset_version": getattr(service, 'ruleset_version', 'unknown'),
                "ruleset_checksum": getattr(service, 'ruleset_checksum', 'unknown')
            }
            
            return config_dict
            
        except Exception as e:
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Config retrieval failed",
                    "message": str(e)
                }
            )
    
    return app
