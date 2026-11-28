package com.tus.ai.minirag.service.rag;

import com.tus.ai.minirag.config.RAGProperties;
import jakarta.validation.constraints.NotNull;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.retrieval.search.DocumentRetriever;
import org.springframework.ai.rag.retrieval.search.VectorStoreDocumentRetriever;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

@Slf4j
@RequiredArgsConstructor
public class HybridDocumentRetriever implements DocumentRetriever {
    private final VectorStoreDocumentRetriever vectorRetriever;
    private final KeywordDocumentRetriever keywordDocumentRetriever;
    private final RAGProperties ragProperties;

    @Override
    public List<Document> retrieve(@NotNull Query query) {
        CompletableFuture<List<Document>> vectorFuture =
                CompletableFuture.supplyAsync(() -> vectorRetriever.retrieve(query));
        CompletableFuture<List<Document>> keywordFuture =
                CompletableFuture.supplyAsync(() -> keywordDocumentRetriever.retrieve(query));
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30);

        List<Document> vectorDocs = getQuietly(vectorFuture, deadline, "vector");
        List<Document> keywordDocs = getQuietly(keywordFuture, deadline, "keyword");

        if (vectorDocs.isEmpty() && keywordDocs.isEmpty()) {
            return List.of();
        }

        if (vectorDocs.isEmpty()) {
            log.info("[Hybrid] keyword retrieval worked, and return total {} docs",
                    keywordDocs.size());
            return keywordDocs;
        }

        if (keywordDocs.isEmpty()) {
            log.info("[Hybrid] vector retrieval worked, and return total {} docs",
                    vectorDocs.size());
            return vectorDocs;
        }

        List<Document> fused = rrfFusion(vectorDocs, keywordDocs);
        log.info("[Hybrid] RRF merging finished: vector={}, keyword={}, after merging={}",
                vectorDocs.size(), keywordDocs.size(), fused);

        return fused;
    }

    private List<Document> getQuietly(CompletableFuture<List<Document>> future,
                                      long deadlineNanos, String label) {
        try {
            long remaining = deadlineNanos - System.nanoTime();
            if (remaining <= 0) {
                future.cancel(true);
                throw new TimeoutException("deadline exceeded");
            }
            return future.get(remaining, TimeUnit.NANOSECONDS);
        } catch (Exception e) {
            log.warn("[Hybrid] {} retrieval failed, degradate: {}",
                    label, e.getMessage());
            return List.of();
        }
    }

    private List<Document> rrfFusion(List<Document> vectorDocs,
                                     List<Document> keywordDocuments) {
        int k = ragProperties.getRrfK();
        int topK = ragProperties.getRetrieveTopK();
        Map<String, Double> scoreMap = new HashMap<>();
        Map<String, Document> docMap = new HashMap<>();

        accumulateScore(vectorDocs, k, scoreMap, docMap);
        accumulateScore(keywordDocuments, k, scoreMap, docMap);

        return scoreMap.entrySet().stream()
                .sorted(Map.Entry.<String, Double>comparingByValue().reversed())
                .limit(topK)
                .map(entry -> docMap.get(entry.getKey()))
                .filter(Objects::nonNull)
                .toList();
    }

    private void accumulateScore(List<Document> docs, int k,
                                 Map<String, Double> scoreMap,
                                 Map<String, Document> docMap) {
        for (int i = 0; i < docs.size(); i++) {
            Document doc = docs.get(i);
            String docId = doc.getId();
            scoreMap.merge(docId, 1.0 / (k + i + 1), Double::sum);
            docMap.putIfAbsent(docId, doc);
        }
    }
}
