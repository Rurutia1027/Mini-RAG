package com.tus.ai.minirag.evaluator.offline;

import org.springframework.ai.document.Document;

import java.util.List;
import java.util.Locale;

public record EvalCase(String id, String query, String category, String expectedAnswer,
                       List<Evidence> relevant) {
    public record Evidence(String source, List<String> evidence) {
    }

    public boolean inScope() {
        return relevant != null && !relevant.isEmpty();
    }

    public boolean isRelevant(String source, String text) {
        if (source == null || text == null || !inScope()) {
            return false;
        }
        String normalizedText = normalize(text);
        for (Evidence item : relevant) {
            if (!item.source().equals(source)) {
                continue;
            }
            for (String phrase : item.evidence()) {
                if (normalizedText.contains(normalize(phrase))) {
                    return true;
                }
            }
        }
        return false;
    }

    public boolean isRelevant(Document doc) {
        Object source = doc.getMetadata().get("source");
        return isRelevant(source == null ? null : source.toString(), doc.getText());
    }

    private static String normalize(String text) {
        return text.toLowerCase(Locale.ROOT).replaceAll("\\s+", " ").trim();
    }
}
