package com.tus.ai.minirag.service.rag;

import com.tus.ai.minirag.config.RAGProperties;
import jakarta.validation.constraints.NotNull;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.retrieval.search.DocumentRetriever;
import org.springframework.ai.rag.retrieval.search.VectorStoreDocumentRetriever;

import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

@Slf4j
@RequiredArgsConstructor
public class KeywordDocumentRetriever implements DocumentRetriever {
    private static final Pattern KB_PATTERN = Pattern.compile("kb\\s*==\\s*'([^']*)'");
    private final ElasticsearchDocumentRepository esRepository;
    private final RAGProperties ragProperties;

    @Override
    public @NotNull List<Document> retrieve(@NotNull Query query) {
        String kb = extractKb(query);
        int topK = ragProperties.getKeywordTopK();
        log.info("[Keyword] begin BM25 retrieval, query='{}', kb='{}', topK='{}'",
                query.text(), kb, topK);
        return esRepository.search(query.text(), kb, topK);
    }

    private String extractKb(Query query) {
        Object filterExpr =
                query.context().get(VectorStoreDocumentRetriever.FILTER_EXPRESSION);
        if (filterExpr instanceof String expr) {
            Matcher matcher = KB_PATTERN.matcher(expr);
            if (matcher.find()) {
                // if there are anything can match
                return matcher.group(1);
            }
        }
        // no matching content
        return null;
    }
}
