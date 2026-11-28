package com.tus.ai.minirag.service.rag;

import com.tus.ai.minirag.config.RAGProperties;
import com.tus.ai.minirag.service.RerankService;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.postretrieval.document.DocumentPostProcessor;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.List;

@Slf4j
@Component
public class RerankDocumentPostProcessor implements DocumentPostProcessor {
    private final RerankService rerankService;
    private final RAGProperties ragProperties;

    public RerankDocumentPostProcessor(RerankService rerankService, RAGProperties ragProperties) {
        this.rerankService = rerankService;
        this.ragProperties = ragProperties;
    }

    @Override
    public List<Document> process(Query query, List<Document> documents) {
        if (documents.isEmpty()) {
            return List.of();
        }

        int safeTopN = Math.max(1, ragProperties.getRerankTopN());
        List<Document> validCandidates = new ArrayList<>();
        List<String> candidateTexts = new ArrayList<>();
        for (Document document : documents) {
            String text = safeText(document);
            if (text.isBlank()) {
                continue;
            }
            validCandidates.add(document);
            candidateTexts.add(truncate(text, ragProperties.getRerankMaxDocumentChars()));
        }

        if (validCandidates.isEmpty()) {
            return List.of();
        }

        if (!ragProperties.isRerankEnabled()) {
            List<Document> kept = fallbackByVectorStore(validCandidates, safeTopN);
            log.info("[Rerank] disabled, kept {} documents by retrieval score", kept.size());
            return kept;
        }

        try {
            List<RerankService.RerankItem> rerankResults = rerankService.rerank(query.text(),
                    candidateTexts, safeTopN);
            List<Document> reranked = pickByRerankResults(validCandidates, rerankResults,
                    safeTopN);
            if (!reranked.isEmpty()) {
                log.info("[Rerank] {} total documents -> Rerank remain total {}",
                        documents.size(), reranked.size());
                return reranked;
            }
        } catch (Exception e) {
            log.warn("[Rerank] failed, degraded into vectore score ranking, reason={}",
                    e.getMessage());
        }

        List<Document> fallback = fallbackByVectorScore(validCandidates, safeTopN);
        log.info("[Rerank] degraded ranking remaining documents {}", fallback.size());
        return fallback;
    }

    private List<Document> pickByRerankResults(List<Document> candidates,
                                               List<RerankService.RerankItem> results,
                                               int topN) {
        // TODO
        return List.of();
    }

    private List<Document> fallbackByVectorScore(List<Document> candidates, int topN) {
        // TODO
        return List.of();
    }

    private double vectorStore(Document document) {
        // TODO
        return 0.0;
    }

    private String safeText(Document document) {
        // TODO
        return new String();
    }

    private String truncate(String value, int maxLen) {
        if (value == null || value.length() <= maxLen) {
            return value;
        }
        return value.substring(0, maxLen);
    }
}
