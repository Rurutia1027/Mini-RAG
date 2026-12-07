package com.tus.ai.minirag.evaluator.offline;

import org.springframework.ai.document.Document;

import java.util.ArrayList;
import java.util.List;

public final class RetrievalMetrics {
    public static final int[] HIT_KS = {1, 3, 5};
    public static final int RECALL_K = 5;

    private RetrievalMetrics() {
    }

    public record CaseResult(EvalCase evalCase, List<Integer> relevantRanks,
                             int totalRelevant, int retrieved) {
        public int firstRelevantRank() {
            return relevantRanks.isEmpty() ? 0 : relevantRanks.get(0);
        }

        public boolean hit(int k) {
            int first = firstRelevantRank();
            return first > 0 && first <= k;
        }

        public double recall(int k) {
            if (totalRelevant == 0) {
                return 0.0;
            }
            long found = relevantRanks.stream().filter(rank -> rank <= k).count();
            return (double) found / totalRelevant;
        }

        public double reciprocalRank() {
            int first = firstRelevantRank();
            return first == 0 ? 0.0 : 1.0 / first;
        }
    }

    public record Summary(int caseCount, double[] hitAtk, double recallAtk, double mrr) {
    }

    public static CaseResult evaluate(EvalCase evalCase, List<Document> retrieved,
                                      List<Document> corpusChunks) {
        List<Integer> ranks = new ArrayList<>();
        for (int i = 0; i < retrieved.size(); i++) {
            if (evalCase.isRelevant(retrieved.get(i))) {
                ranks.add(i + 1);
            }
        }
        int totalRelevant = (int) corpusChunks.stream().filter(evalCase::isRelevant).count();
        return new CaseResult(evalCase, ranks, totalRelevant, retrieved.size());
    }

    public static Summary summarize(List<CaseResult> results) {
        int n = results.size();
        double[] hitAtk = new double[HIT_KS.length];
        if (n == 0) {
            return new Summary(0, hitAtk, 0, 0);
        }
        for (int i = 0; i < HIT_KS.length; i++) {
            int k = HIT_KS[i];
            hitAtk[i] = results.stream().filter(r -> r.hit(k)).count() / (double) n;
        }

        double recall =
                results.stream().mapToDouble(r -> r.recall(RECALL_K)).average().orElse(0);
        double mrr =
                results.stream().mapToDouble(CaseResult::reciprocalRank).average().orElse(0);
        return new Summary(n, hitAtk, recall, mrr);
    }
}
