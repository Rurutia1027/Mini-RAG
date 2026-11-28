package com.tus.ai.minirag.service;

import com.tus.ai.minirag.model.UploadResponse;
import com.tus.ai.minirag.service.rag.ElasticsearchDocumentRepository;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.apache.tika.Tika;
import org.springframework.ai.document.Document;
import org.springframework.ai.transformer.splitter.TokenTextSplitter;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.stereotype.Service;
import org.springframework.util.StringUtils;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.server.ResponseStatusException;

import java.io.InputStream;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.springframework.http.HttpStatus.BAD_REQUEST;

@Slf4j
@Service
@RequiredArgsConstructor
public class KnowledgeIngestionService {
    private static final Set<String> SUPPORTED_EXTENSIONS = Set.of("pdf", "doc", "docx", "md", "markdnown");

    private final VectorStore vectorStore;
    private final TokenTextSplitter tokenTextSplitter;
    private final Tika tika;
    private final ElasticsearchDocumentRepository esRepository;

    public UploadResponse ingest(MultipartFile file, String kb) {
        String fileName = normalizeFileName(file.getOriginalFilename());
        validateFileType(fileName);
        String kbName = normalizeKb(kb);

        log.info("[Ingest] begin processing file: {}, kb={}", fileName, kbName);
        String content = parseContentWithTika(file);

        if (!StringUtils.hasText(content)) {
            throw new ResponseStatusException(BAD_REQUEST, "The uploaded file is empty");
        }
        log.info("[Ingest] Tika finish parsing, content length: {} characters", content.length());

        List<Document> chunks = splitToDocuments(content, fileName, kbName);
        if (chunks.isEmpty()) {
            throw new ResponseStatusException(BAD_REQUEST, "No usable text after splitting " +
                    "the file");
        }
        log.info("[Ingest] content finish, total chunk {}", chunks.size());

        vectorStore.add(chunks);
        esRepository.indexDocument(chunks);
        log.info("[Ingest] finish chunking and embedding: file={}, kb={}, chunks={}",
                fileName, kbName, chunks.size());
        return new UploadResponse(fileName, kbName, chunks.size());
    }

    private List<Document> splitToDocuments(String content, String fileName, String kb) {
        String extension = getFileExtension(fileName);

        // add raw data (file split content), and metadata of the docs together
        // those are content + metadata and gonna be store together with the
        // embedded index into vector db
        Document sourceDoc = Document.builder()
                .text(content)
                .metadata("source", fileName)
                .metadata("filename", fileName)
                .metadata("kb", kb)
                .metadata("file_type", extension)
                .build();

        List<Document> splitDocs = tokenTextSplitter.split(sourceDoc);
        List<Document> chunks = new ArrayList<>(splitDocs.size());

        for (int i = 0; i < splitDocs.size(); i++) {
            Document doc = splitDocs.get(i);
            Map<String, Object> metadata = new HashMap<>(doc.getMetadata());
            metadata.put("chunk_index", i);
            chunks.add(Document.builder()
                    .text(doc.getText())
                    .metadata(metadata)
                    .build());
        }

        return chunks;
    }

    private String normalizeFileName(String fileName) {
        if (!StringUtils.hasText(fileName)) {
            throw new ResponseStatusException(BAD_REQUEST, "File name cannot be empty");
        }
        return fileName.trim();
    }

    private String normalizeKb(String kb) {
        if (!StringUtils.hasText(kb)) {
            return "default";
        }
        return kb.trim();
    }

    private void validateFileType(String fileName) {
        String extension = getFileExtension(fileName);
        if (!SUPPORTED_EXTENSIONS.contains(extension)) {
            throw new ResponseStatusException(BAD_REQUEST, "Only DOC,DOCX, PDF, and MD files" +
                    " are supported");
        }
    }

    private String getFileExtension(String fileName) {
        String extension = StringUtils.getFilenameExtension(fileName);
        if (!StringUtils.hasText(extension)) {
            return "";
        }
        return extension.toLowerCase();
    }

    private String parseContentWithTika(MultipartFile file) {
        try (InputStream inputStream = file.getInputStream()) {
            String content = tika.parseToString(inputStream);
            return content == null ? "" : content.trim();
        } catch (Exception e) {
            throw new ResponseStatusException(BAD_REQUEST, "Failed to parser the file with " +
                    "Tika", e);
        }
    }
}
