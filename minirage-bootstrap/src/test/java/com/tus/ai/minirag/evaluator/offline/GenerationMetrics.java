package com.tus.ai.minirag.evaluator.offline;

import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.function.Function;
import java.util.function.Predicate;

public final class GenerationMetrics {
    private static final List<String> REFUSAL_MARKERS = List.of(
            "not enough evidence",
            "no relevant information",
            "cannot find",
            "can't find",
            "could not find");

    private GenerationMetrics() {
    }

    public record Score(int score, String label, String reason) {
    }

    public record GenerationResult(boolean inScope, String answer,
                                   Score faithfulness, Score relevance, Score correctness) {
        public boolean refused() {
            return isRefusal(answer);
        }
    }

    /**
     * Summarized indicators
     *
     * @param caseCount
     * @param faithfulnessAvg
     * @param relevancyAvg
     * @param correctnessAvg
     * @param correctRate
     * @param hallucinationRate
     * @param falseRefusalRate
     * @param ossRefusalRate
     * @param judgeErrors
     */
    public record Summary(int caseCount, double faithfulnessAvg, double relevancyAvg,
                          double correctnessAvg, double correctRate, double hallucinationRate,
                          double falseRefusalRate, double ossRefusalRate, int judgeErrors) {

    }

    public static boolean isRefusal(String answer) {
        if (answer == null || answer.isBlank()) {
            return true;
        }
        String normalized = answer.toLowerCase(Locale.ROOT);
        return REFUSAL_MARKERS.stream().anyMatch(normalized::contains);
    }

    public static Summary summarize(List<GenerationResult> results) {
        List<GenerationResult> inScope =
                results.stream().filter(GenerationResult::inScope).toList();
        List<GenerationResult> outOfScope =
                results.stream().filter(r -> !r.inScope).toList();

        int judgeErrors = 0;
        for (GenerationResult r : results) {
            judgeErrors += (r.faithfulness() == null ? 1 : 0)
                    + (r.relevance() == null ? 1 : 0)
                    + (r.correctness() == null ? 1 : 0);
        }

        return new Summary(
                results.size(),
                average(results, r -> r.faithfulness() == null ? null :
                        r.faithfulness().score()),
                average(results, r -> r.relevance() == null ? null : r.relevance().score()),
                average(results, r -> r.correctness() == null ? null :
                        r.correctness().score()),
                rate(results, r -> r.correctness() != null,
                        r -> r.correctness().score() >= 4),
                rate(results, r -> r.faithfulness() != null,
                        r -> r.faithfulness().score() <= 2),
                rate(inScope, r -> true, GenerationResult::refused),
                rate(outOfScope, r -> true, GenerationResult::refused),
                judgeErrors
        );
    }

    private static double average(List<GenerationResult> results, Function<GenerationResult,
            Integer> scorer) {
        return results.stream().map(scorer).filter(Objects::nonNull)
                .mapToInt(Integer::intValue).average().orElse(Double.NaN);
    }

    private static double rate(List<GenerationResult> results,
                               Predicate<GenerationResult> applicable,
                               Predicate<GenerationResult> matched) {
        List<GenerationResult> based = results.stream().filter(applicable).toList();
        if (based.isEmpty()) {
            return Double.NaN;
        }
        return based.stream().filter(matched).count() / (double) based.size();
    }
}
