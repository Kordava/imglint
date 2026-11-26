"""Build consistent API errors and log their request context."""

import logging
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, Optional
from fastapi import HTTPException
from .models.models import ValidationError

logger = logging.getLogger(__name__)


class ErrorHandler:
    """Standardized API errors and contextual logging."""
    
    ERROR_CODES = {
        'UNSUPPORTED_FORMAT': 'Неподдерживаемый формат файла',
        'FILE_TOO_LARGE': 'Файл слишком большой',
        'INVALID_IMAGE': 'Некорректное изображение',
        'TOO_MANY_REQUESTS': 'Слишком много запросов',
        'REQUEST_TIMEOUT': 'Превышено время ожидания запроса',
        'PROCESSING_ERROR': 'Ошибка обработки изображения',
        'INTERNAL_SERVER_ERROR': 'Внутренняя ошибка сервера',
        'VALIDATION_TIMEOUT': 'Превышено время валидации',
        'BATCH_SIZE_EXCEEDED': 'Превышено количество изображений в пакете',
        'BATCH_TOTAL_SIZE_EXCEEDED': 'Превышен общий размер пакета'
    }
    
    @staticmethod
    def create_error_response(
        error_code: str,
        message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        trace_id: Optional[str] = None
    ) -> ValidationError:
        """Build an error payload with optional details and a trace ID."""
        if error_code not in ErrorHandler.ERROR_CODES:
            error_code = 'INTERNAL_SERVER_ERROR'
        
        if message is None:
            message = ErrorHandler.ERROR_CODES[error_code]
        
        if trace_id is None:
            trace_id = f"trace_{uuid.uuid4().hex[:12]}"
        
        return ValidationError(
            error_code=error_code,
            message=message,
            details=details or {},
            timestamp=datetime.now(timezone.utc),
            trace_id=trace_id
        )
    
    @staticmethod
    def create_http_exception(
        error_code: str,
        status_code: int = 400,
        message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None
    ) -> HTTPException:
        """Wrap a standardized error in an HTTP exception."""
        error_response = ErrorHandler.create_error_response(
            error_code=error_code,
            message=message,
            details=details
        )
        
        return HTTPException(
            status_code=status_code,
            detail=error_response.model_dump()
        )
    
    @staticmethod
    def handle_validation_error(error: Exception, trace_id: Optional[str] = None) -> HTTPException:
        """Map a validation error to an HTTP response."""
        error_str = str(error).lower()
        
        if 'timeout' in error_str or 'time' in error_str:
            return ErrorHandler.create_http_exception(
                error_code='VALIDATION_TIMEOUT',
                status_code=408,
                message=f"Превышено время валидации: {str(error)}",
                details={'original_error': str(error)},
            )
        elif 'format' in error_str or 'type' in error_str:
            return ErrorHandler.create_http_exception(
                error_code='INVALID_IMAGE',
                status_code=400,
                message=f"Некорректное изображение: {str(error)}",
                details={'original_error': str(error)},
            )
        else:
            return ErrorHandler.create_http_exception(
                error_code='PROCESSING_ERROR',
                status_code=500,
                message=f"Ошибка обработки: {str(error)}",
                details={'original_error': str(error)},
            )
    
    @staticmethod
    def log_error(error_code: str, message: str, details: Optional[Dict[str, Any]] = None, trace_id: Optional[str] = None):
        """Log an error with its request context."""
        log_data = {
            'error_code': error_code,
            'message': message,
            'trace_id': trace_id,
            'details': details or {}
        }
        
        logger.error(f"API Error: {log_data}")


