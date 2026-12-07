package com.tus.ai.minirag.evaluator.offline;

import org.springframework.ai.document.Document;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.postretrieval.document.DocumentPostProcessor;
import org.springframework.ai.rag.preretrieval.query.transformation.QueryTransformer;
import org.springframework.ai.rag.retrieval.search.DocumentRetriever;
import org.springframework.ai.rag.retrieval.search.VectorStoreDocumentRetriever;

import java.util.List;
import java.util.Map;

public class EvalPipeline {
    public record Retrieval(String rewrittenQuery, List<Document> docs) {
    }

    private final String name;
    private final DocumentRetriever retriever;
    private final QueryTransformer rewritter;
    private final DocumentPostProcessor postProcessor;
    private final boolean generation;

    public EvalPipeline(String name, DocumentRetriever retriever, QueryTransformer rewritter,
                        DocumentPostProcessor postProcessor, boolean generation) {
        this.name = name;
        this.retriever = retriever;
        this.rewritter = rewritter;
        this.postProcessor = postProcessor;
        this.generation = generation;
    }

    public String getName() {
        return name;
    }

    public boolean generation() {
        return this.generation;
    }

    public Retrieval retrieve(String questin, String filter) {
        Query original = Query.builder()
                .text(questin)
                .context(Map.of(VectorStoreDocumentRetriever.FILTER_EXPRESSION, filter))
                .build();
        Query effective = rewritter == null ? original : rewritter.transform(original);
        List<Document> docs = retriever.retrieve(effective);
        if (postProcessor != null) {
            docs = postProcessor.process(original, docs);
        }
        return new Retrieval(effective.text(), docs);
    }
}
