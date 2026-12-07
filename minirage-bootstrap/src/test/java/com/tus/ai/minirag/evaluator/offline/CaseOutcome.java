package com.tus.ai.minirag.evaluator.offline;

import org.springframework.ai.document.Document;

import java.util.List;

public record CaseOutcome(EvalCase evalCase, String rewrittenQuery, List<Document> docs,
                          RetrievalMetrics.CaseResult retrieval,
                          GenerationMetrics.GenerationResult generation) {
}
