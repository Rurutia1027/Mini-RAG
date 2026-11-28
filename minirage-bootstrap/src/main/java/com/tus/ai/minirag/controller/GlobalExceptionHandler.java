package com.tus.ai.minirag.controller;

import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MaxUploadSizeExceededException;

import java.util.Map;

@RestController
public class GlobalExceptionHandler {
    @ExceptionHandler(MaxUploadSizeExceededException.class)
    public ResponseEntity<Map<String, Object>> handleMaxUploadSizeExceeded(MaxUploadSizeExceededException ex) {
        Map<String, Object> body = Map.of(
                "code", "MAX_UPLOAD_SIZE_EXCEEDED",
                "message", "File exceeds the size limit. Keep it under 20MB."
        );
        return ResponseEntity.status(ex.getStatusCode()).body(body);
    }
}
