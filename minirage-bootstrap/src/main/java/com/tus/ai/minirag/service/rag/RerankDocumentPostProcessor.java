package com.tus.ai.minirag.service.rag;

import com.tus.ai.minirag.config.RAGProperties;
import com.tus.ai.minirag.service.RerankService;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.postretrieval.document.DocumentPostProcessor;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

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
            List<Document> kept = fallbackByVectorScore(validCandidates, safeTopN);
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
        if (results == null || results.isEmpty()) {
            return List.of();
        }

        List<Document> picked = new ArrayList<>();
        Set<Integer> seen = new LinkedHashSet<>();
        for (RerankService.RerankItem result : results) {
            int index = result.index();
            if (index < 0 || index >= candidates.size() || !seen.add(index)) {
                continue;
            }
            picked.add(candidates.get(index));
            if (picked.size() >= topN) {
                break;
            }
        }
        return picked;
    }

    private List<Document> fallbackByVectorScore(List<Document> candidates, int topN) {
        return candidates.stream()
                .sorted(Comparator.comparingDouble(this::vectorScore).reversed())
                .limit(topN)
                .toList();
    }

    private double vectorScore(Document document) {
        if (document == null || document.getScore() == null) {
            return 0.0;
        }
        return document.getScore();
    }

    private String safeText(Document document) {
        if (document == null || document.getText() == null) {
            return "";
        }
        return document.getText().trim();
    }

    private String truncate(String value, int maxLen) {
        if (value == null || value.length() <= maxLen) {
            return value;
        }
        return value.substring(0, maxLen);
    }
}
