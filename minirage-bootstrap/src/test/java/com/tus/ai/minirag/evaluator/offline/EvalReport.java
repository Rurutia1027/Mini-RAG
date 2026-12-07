package com.tus.ai.minirag.evaluator.offline;

import com.tus.ai.minirag.evaluator.offline.GenerationMetrics.GenerationResult;
import com.tus.ai.minirag.evaluator.offline.RetrievalMetrics.CaseResult;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeSet;

/**
 * Renders the evaluation results as a Markdown report and exports them as metric samples (pushed to the
 * Grafana dashboard). Pure functions, which makes it easy to unit test.
 */
public final class EvalReport {

    /** Summary category: aggregates all in-scope cases. */
    public static final String ALL = "all";

    private EvalReport() {
    }

    /**
     * Run environment information shown in the report header.
     */
    public record RunInfo(int fileCount, int chunkCount, int chunkSize, int minChunkSizeChars,
                          int retrieveTopK, int keywordTopK, int rrfK, int rerankTopN, String embeddingModel) {
    }

    /**
     * A single metric sample (gauge).
     */
    public record Sample(String name, Map<String, String> labels, double value) {
    }

    public static String markdown(RunInfo info, List<EvalCase> cases,
                                  Map<String, List<CaseOutcome>> outcomes, List<String> notes,
                                  String badCasePipeline) {
        StringBuilder sb = new StringBuilder();
        long inScope = cases.stream().filter(EvalCase::inScope).count();

        sb.append("# RAG Offline Evaluation Report\n\n");
        sb.append(String.format("- Corpus: %d files, %d chunks (chunk-size=%d, min-chunk-size-chars=%d)%n",
                info.fileCount(), info.chunkCount(), info.chunkSize(), info.minChunkSizeChars()));
        sb.append(String.format("- Eval cases: %d (%d in the knowledge base, %d out of scope)%n",
                cases.size(), inScope, cases.size() - inScope));
        sb.append(String.format("- Retrieval params: vector top-%d, BM25 top-%d, RRF k=%d, Rerank/truncation top-%d; Embedding=%s%n",
                info.retrieveTopK(), info.keywordTopK(), info.rrfK(), info.rerankTopN(), info.embeddingModel()));
        for (String note : notes) {
            sb.append("- ⚠️ ").append(note).append('\n');
        }
        sb.append('\n');

        appendRetrieval(sb, cases, outcomes);
        appendGeneration(sb, outcomes, badCasePipeline);
        return sb.toString();
    }

    // ------------------------------------------------------------------ Retrieval layer

    private static void appendRetrieval(StringBuilder sb, List<EvalCase> cases, Map<String, List<CaseOutcome>> outcomes) {
        sb.append("## Retrieval metrics (in-knowledge-base cases only)\n\n");
        sb.append("> Hit@K: whether any relevant chunk is in the top K; Recall@5: the fraction of relevant chunks that were retrieved; MRR: the mean reciprocal rank of the first relevant chunk. ")
                .append("Pipelines with Rerank / truncation return only the top-N results in the end.\n\n");
        appendRetrievalTable(sb, outcomes, ALL);

        for (String category : inScopeCategories(cases)) {
            long count = cases.stream().filter(c -> c.inScope() && c.category().equals(category)).count();
            sb.append(String.format("%n### Category: %s (%d cases)%n%n", category, count));
            appendRetrievalTable(sb, outcomes, category);
        }

        sb.append("\n### Per-case results (rank of the first relevant chunk; `-` means no hit in the final results)\n\n");
        sb.append("| id | category | question |");
        outcomes.keySet().forEach(name -> sb.append(' ').append(name).append(" |"));
        sb.append("\n|---|---|---|").append("---|".repeat(outcomes.size())).append('\n');
        for (EvalCase c : cases) {
            if (!c.inScope()) {
                continue;
            }
            sb.append("| ").append(c.id()).append(" | ").append(c.category()).append(" | ")
                    .append(c.query().replace("|", "\\|")).append(" |");
            for (List<CaseOutcome> list : outcomes.values()) {
                int rank = find(list, c).retrieval().firstRelevantRank();
                sb.append(' ').append(rank == 0 ? "-" : String.valueOf(rank)).append(" |");
            }
            sb.append('\n');
        }
    }

    private static void appendRetrievalTable(StringBuilder sb, Map<String, List<CaseOutcome>> outcomes, String category) {
        sb.append("| Pipeline |");
        for (int k : RetrievalMetrics.HIT_KS) {
            sb.append(" Hit@").append(k).append(" |");
        }
        sb.append(" Recall@").append(RetrievalMetrics.RECALL_K).append(" | MRR |\n");
        sb.append("|---|").append("---|".repeat(RetrievalMetrics.HIT_KS.length + 2)).append('\n');

        for (Map.Entry<String, List<CaseOutcome>> entry : outcomes.entrySet()) {
            RetrievalMetrics.Summary s = RetrievalMetrics.summarize(retrievalResults(entry.getValue(), category));
            sb.append("| ").append(entry.getKey()).append(" |");
            for (double hit : s.hitAtk()) {
                sb.append(' ').append(pct(hit)).append(" |");
            }
            sb.append(' ').append(pct(s.recallAtk())).append(" | ").append(num(s.mrr(), 3)).append(" |\n");
        }
    }

    // ------------------------------------------------------------------ Generation layer

    private static void appendGeneration(StringBuilder sb, Map<String, List<CaseOutcome>> outcomes, String badCasePipeline) {
        Map<String, List<CaseOutcome>> generated = new LinkedHashMap<>();
        outcomes.forEach((name, list) -> {
            if (list.stream().allMatch(o -> o.generation() != null)) {
                generated.put(name, list);
            }
        });

        sb.append("\n## Generation metrics (LLM-as-Judge, scores 1-5)\n\n");
        if (generated.isEmpty()) {
            sb.append("The generation-layer evaluation was not run this time; see the notes above for the reason.\n");
            return;
        }
        sb.append("> Faithfulness: whether the answer is based only on the retrieved content; Relevancy: whether it answers the question; Correctness: whether it agrees with the reference answer (a score >= 4 counts as correct); ")
                .append("Hallucination rate: the fraction of cases with faithfulness <= 2; False refusal: refusing although the knowledge base has the answer; OOS refusal: correctly refusing when the knowledge base has no answer.\n\n");
        sb.append("| Pipeline | Faithfulness | Relevancy | Correctness score | Correct rate | Hallucination rate | False refusal rate | OOS refusal rate | Judge errors |\n");
        sb.append("|---|---|---|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<CaseOutcome>> entry : generated.entrySet()) {
            GenerationMetrics.Summary s = GenerationMetrics.summarize(generationResults(entry.getValue()));
            sb.append(String.format("| %s | %s | %s | %s | %s | %s | %s | %s | %d |%n", entry.getKey(),
                    num(s.faithfulnessAvg(), 2), num(s.relevancyAvg(), 2), num(s.correctnessAvg(), 2),
                    pct(s.correctRate()), pct(s.hallucinationRate()), pct(s.falseRefusalRate()),
                    pct(s.ossRefusalRate()), s.judgeErrors()));
        }

        sb.append("\n### Per-case correctness scores\n\n| id | category | question |");
        generated.keySet().forEach(name -> sb.append(' ').append(name).append(" |"));
        sb.append("\n|---|---|---|").append("---|".repeat(generated.size())).append('\n');
        List<CaseOutcome> first = generated.values().iterator().next();
        for (CaseOutcome o : first) {
            EvalCase c = o.evalCase();
            sb.append("| ").append(c.id()).append(" | ").append(c.category()).append(" | ")
                    .append(c.query().replace("|", "\\|")).append(" |");
            for (List<CaseOutcome> list : generated.values()) {
                GenerationMetrics.Score score = find(list, c).generation().correctness();
                sb.append(' ').append(score == null ? "?" : String.valueOf(score.score())).append(" |");
            }
            sb.append('\n');
        }

        String target = generated.containsKey(badCasePipeline) ? badCasePipeline : generated.keySet().iterator().next();
        appendBadCases(sb, target, generated.get(target));
    }

    private static void appendBadCases(StringBuilder sb, String pipeline, List<CaseOutcome> list) {
        sb.append(String.format("%n### Bad cases: %s (correctness score < 4)%n%n", pipeline));
        boolean any = false;
        for (CaseOutcome o : list) {
            GenerationResult g = o.generation();
            if (g.correctness() == null || g.correctness().score() >= 4) {
                continue;
            }
            any = true;
            sb.append(String.format("- **%s** %s%n", o.evalCase().id(), o.evalCase().query()));
            sb.append(String.format("  - Expected: %s%n", o.evalCase().expectedAnswer()));
            sb.append(String.format("  - Actual: %s%n", g.answer().replace("\n", " ")));
            sb.append(String.format("  - Scores: faithfulness %s / relevancy %s / correctness %d; judge reason: %s%n",
                    scoreText(g.faithfulness()), scoreText(g.relevance()), g.correctness().score(),
                    g.correctness().reason()));
            sb.append("  - Attribution: ").append(attribute(o)).append('\n');
        }
        if (!any) {
            sb.append("- None\n");
        }
    }

    /**
     * Attribution rules: first check whether retrieval handed the relevant chunk to the model, then check
     * whether the model stayed faithful to the retrieved content.
     */
    static String attribute(CaseOutcome o) {
        GenerationResult g = o.generation();
        if (!o.evalCase().inScope()) {
            return g.refused()
                    ? "[Judge deviation] The model refused but was still marked wrong; please review manually"
                    : "[Generation stage] The knowledge base has no answer, yet the model did not refuse (fabrication)";
        }
        if (o.retrieval() != null && o.retrieval().firstRelevantRank() == 0) {
            return g.refused()
                    ? "[Retrieval stage] The relevant chunk did not reach the final context, so the model refused"
                    : "[Retrieval stage] The relevant chunk did not reach the final context";
        }
        if (g.refused()) {
            return "[Generation stage] The relevant chunk was in the context, but the model still refused (false refusal)";
        }
        if (g.faithfulness() != null && g.faithfulness().score() <= 3) {
            return "[Generation stage] The answer is inconsistent with the retrieved content: fabrication or extra inference";
        }
        return "[Knowledge base / annotation] Retrieval and generation both look fine; check whether the chunk content or the reference answer is reasonable";
    }

    // ------------------------------------------------------------------ Metric samples

    /**
     * Exports metric samples. Ratio metrics are fractions in 0-1, score metrics stay on the 1-5 scale, and
     * metrics with no applicable cases (NaN) are not exported.
     */
    public static List<Sample> samples(RunInfo info, List<EvalCase> cases,
                                       Map<String, List<CaseOutcome>> outcomes, long runTimestampSeconds) {
        List<Sample> samples = new ArrayList<>();
        long inScope = cases.stream().filter(EvalCase::inScope).count();

        samples.add(sample("tinyrag_eval_run_timestamp_seconds", Map.of(), runTimestampSeconds));
        samples.add(sample("tinyrag_eval_cases", Map.of("kind", "in_scope"), inScope));
        samples.add(sample("tinyrag_eval_cases", Map.of("kind", "out_of_scope"), cases.size() - inScope));
        samples.add(sample("tinyrag_eval_config_info", Map.of(
                "chunk_size", String.valueOf(info.chunkSize()),
                "retrieve_top_k", String.valueOf(info.retrieveTopK()),
                "keyword_top_k", String.valueOf(info.keywordTopK()),
                "rrf_k", String.valueOf(info.rrfK()),
                "rerank_top_n", String.valueOf(info.rerankTopN()),
                "embedding_model", String.valueOf(info.embeddingModel())), 1));

        List<String> categories = new ArrayList<>(List.of(ALL));
        categories.addAll(inScopeCategories(cases));

        for (Map.Entry<String, List<CaseOutcome>> entry : outcomes.entrySet()) {
            String pipeline = entry.getKey();
            for (String category : categories) {
                List<CaseResult> results = retrievalResults(entry.getValue(), category);
                if (results.isEmpty()) {
                    continue;
                }
                RetrievalMetrics.Summary s = RetrievalMetrics.summarize(results);
                for (int i = 0; i < RetrievalMetrics.HIT_KS.length; i++) {
                    samples.add(sample("tinyrag_eval_retrieval_hit_ratio", Map.of("pipeline", pipeline,
                            "category", category, "k", String.valueOf(RetrievalMetrics.HIT_KS[i])), s.hitAtk()[i]));
                }
                samples.add(sample("tinyrag_eval_retrieval_recall_ratio", Map.of("pipeline", pipeline,
                        "category", category, "k", String.valueOf(RetrievalMetrics.RECALL_K)), s.recallAtk()));
                samples.add(sample("tinyrag_eval_retrieval_mrr", Map.of("pipeline", pipeline, "category", category), s.mrr()));
            }

            if (entry.getValue().stream().allMatch(o -> o.generation() != null)) {
                GenerationMetrics.Summary g = GenerationMetrics.summarize(generationResults(entry.getValue()));
                samples.add(sample("tinyrag_eval_generation_score", Map.of("pipeline", pipeline, "metric", "faithfulness"), g.faithfulnessAvg()));
                samples.add(sample("tinyrag_eval_generation_score", Map.of("pipeline", pipeline, "metric", "relevancy"), g.relevancyAvg()));
                samples.add(sample("tinyrag_eval_generation_score", Map.of("pipeline", pipeline, "metric", "correctness"), g.correctnessAvg()));
                samples.add(sample("tinyrag_eval_generation_ratio", Map.of("pipeline", pipeline, "metric", "correct"), g.correctRate()));
                samples.add(sample("tinyrag_eval_generation_ratio", Map.of("pipeline", pipeline, "metric", "hallucination"), g.hallucinationRate()));
                samples.add(sample("tinyrag_eval_generation_ratio", Map.of("pipeline", pipeline, "metric", "false_refusal"), g.falseRefusalRate()));
                samples.add(sample("tinyrag_eval_generation_ratio", Map.of("pipeline", pipeline, "metric", "oos_refusal"), g.ossRefusalRate()));
                samples.add(sample("tinyrag_eval_judge_errors", Map.of("pipeline", pipeline), g.judgeErrors()));
            }
        }
        return samples.stream().filter(s -> !Double.isNaN(s.value())).toList();
    }

    // ------------------------------------------------------------------ Helpers

    private static Sample sample(String name, Map<String, String> labels, double value) {
        return new Sample(name, labels, value);
    }

    private static List<String> inScopeCategories(List<EvalCase> cases) {
        TreeSet<String> set = new TreeSet<>();
        cases.stream().filter(EvalCase::inScope).forEach(c -> set.add(c.category()));
        return List.copyOf(set);
    }

    private static List<CaseResult> retrievalResults(List<CaseOutcome> list, String category) {
        return list.stream()
                .filter(o -> o.retrieval() != null)
                .filter(o -> ALL.equals(category) || o.evalCase().category().equals(category))
                .map(CaseOutcome::retrieval)
                .toList();
    }

    private static List<GenerationResult> generationResults(List<CaseOutcome> list) {
        return list.stream().map(CaseOutcome::generation).toList();
    }

    private static CaseOutcome find(List<CaseOutcome> list, EvalCase c) {
        return list.stream().filter(o -> o.evalCase().id().equals(c.id())).findFirst().orElseThrow();
    }

    private static String scoreText(GenerationMetrics.Score score) {
        return score == null ? "?" : String.valueOf(score.score());
    }

    static String pct(double value) {
        return Double.isNaN(value) ? "-" : String.format(Locale.ROOT, "%.1f%%", value * 100);
    }

    static String num(double value, int digits) {
        return Double.isNaN(value) ? "-" : String.format(Locale.ROOT, "%." + digits + "f", value);
    }
}
