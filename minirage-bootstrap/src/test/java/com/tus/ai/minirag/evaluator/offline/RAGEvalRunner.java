package com.tus.ai.minirag.evaluator.offline;

import com.google.common.reflect.TypeToken;
import com.google.gson.Gson;
import com.tus.ai.minirag.config.RAGProperties;
import com.tus.ai.minirag.service.KnowledgeIngestionService;
import com.tus.ai.minirag.service.RerankService;
import com.tus.ai.minirag.service.rag.ElasticsearchDocumentRepository;
import com.tus.ai.minirag.service.rag.HybridDocumentRetriever;
import com.tus.ai.minirag.service.rag.KeywordDocumentRetriever;
import com.tus.ai.minirag.service.rag.RerankDocumentPostProcessor;
import com.tus.ai.minirag.service.rag.RewriteQueryTransformer;
import org.apache.tika.Tika;
import org.junit.jupiter.api.Test;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.postretrieval.document.DocumentPostProcessor;
import org.springframework.ai.rag.retrieval.search.VectorStoreDocumentRetriever;
import org.springframework.ai.transformer.splitter.TokenTextSplitter;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.beans.BeanUtils;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.SpringBootConfiguration;
import org.springframework.boot.autoconfigure.EnableAutoConfiguration;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Import;
import org.springframework.core.env.Environment;
import org.springframework.core.io.ClassPathResource;
import org.springframework.core.io.Resource;
import org.springframework.core.io.support.PathMatchingResourcePatternResolver;
import org.springframework.http.MediaType;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.util.StringUtils;
import org.springframework.web.client.RestClient;

import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.Reader;
import java.lang.reflect.Type;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

@SpringBootTest(
        classes = RAGEvalRunner.EvalConfig.class,
        webEnvironment = SpringBootTest.WebEnvironment.NONE,
        properties = {
                "spring.ai.model.audio.speech=none",
                "spring.ai.model.audio.transcription=none",
                "spring.ai.model.image=none",
                "spring.ai.model.moderation=none",
                "spring.ai.mcp.client.enabled=false",
                "app.rag.chunk-size=${eval.chunk-size:128}",
                "app.rag.min-chunk-size-chars=${eval.min-chunk-size-chars:64}"
        })
class RAGEvalRunner {
    static final String EVAL_KB = "eval-retrieval";
    static final String PROD_DEFAULT = "rewrite+hybrid+score-topN";
    private static final String DEFAULT_OLTP_ENDPOINT = "http://localhost:4318";
    private static final String OLTP_INSTANCE = "local";
    private static final String NO_CONTEXT = "(no relevant content was retrieved)";

    private static final String ES_INDEX = "minirag_chunks";
    private static final String DATASET = "eval/eval-dataset.json";
    private static final String CORPUS_PATTERN = "classpath:eval/corpus/*";
    private static final String FILTER = "kb == '" + EVAL_KB + "'";
    private static final Type MAP_TYPE = new TypeToken<Map<String, Object>>() {
    }.getType();
    private static final Type CASE_LIST_TYPE = new TypeToken<List<EvalCase>>() {
    }.getType();

    private final Gson gson = new Gson();

    @Autowired
    private VectorStore vectorStore;

    @Autowired
    private ElasticsearchDocumentRepository esRepository;

    @Autowired
    private RAGProperties ragProperties;

    @Autowired
    private TokenTextSplitter tokenTextSplitter;

    @Autowired
    private Tika tika;

    @Autowired
    private Environment env;

    @Autowired
    private ObjectProvider<ChatModel> chatModelObjectProvider;


    @SpringBootConfiguration
    @EnableAutoConfiguration(excludeName = "org.springframework.ai.vectorstore.milvus.autoconfigure.MilvusVectorStoreAutoConfiguration")
    @EnableConfigurationProperties(RAGProperties.class)
    @Import(ElasticsearchDocumentRepository.class)
    static class EvalConfig {
        @Bean
        Tika tika() {
            return new Tika();
        }

        @Bean
        TokenTextSplitter tokenTextSplitter(RAGProperties props) {
            return TokenTextSplitter.builder()
                    .withChunkSize(props.getChunkSize())
                    .withMinChunkSizeChars(props.getMinChunkSizeChars())
                    .withMinChunkLengthToEmbed(props.getMinChunkLengthToEmbed())
                    .withMaxNumChunks(props.getMaxNumChunks())
                    .withKeepSeparator(true)
                    .build();
        }
    }

    @DynamicPropertySource
    static void chatModelSwitch(DynamicPropertyRegistry registry) {
        registry.add("spring.ai.model.chat", () -> hashChatKey() ? "openai" : "none");
    }

    private static boolean hashChatKey() {
        return StringUtils.hasText(System.getenv("DEEPSEEK_API_KEY"))
                || StringUtils.hasText(System.getProperty("DEEPSEEK_API_KEY"));
    }

    // ===
    @Test
    void evaluate() throws Exception {
        List<EvalCase> cases = loadDataset();
        assertFalse(cases.isEmpty(), "evaluation dataset is empty");

        cleanup();

        try {
            int ingestedChunks = ingestCorpus();
            List<Document> corpusChunks = snapshotCorpus(ingestedChunks);
            verifyGoldAnnotations(cases, corpusChunks);

            List<String> notes = new ArrayList<>();
            ChatModel chatModel = chatModelObjectProvider.getIfAvailable();
            if (chatModel == null) {
                notes.add("DEEPSEEK_API_KEY haven't been configured yet: skip over Query " +
                        "rewrite and generation evaluation layers, only evaluate retrieval " +
                        "layer");
            } else {
                preflight(chatModel);
            }

            boolean generationEnabled =
                    chatModel != null && !"false".equalsIgnoreCase(env.getProperty("eval" +
                            ".generation"));
            if (chatModel != null && !generationEnabled) {
                notes.add("eval.generation=false: skip over generate evaluation layer");
            }

            CountingRerankService rerankService = buildRerankService();
            if (rerankService == null) {
                notes.add("Rerank requires RERANK_MODEL, RERANK_ENDPOINT and API KEYs, " +
                        "reranking flow skip over");
            }

            // retrieve configurations and available model api keys get collection of
            // pipelines
            List<EvalPipeline> pipelines = filterPipelines(buildPipelines(chatModel,
                    rerankService, generationEnabled));

            // entry points of
            Map<String, List<CaseOutcome>> outcomes = runAll(pipelines, cases, corpusChunks,
                    chatModel, generationEnabled);

            if (rerankService != null && rerankService.failures.get() > 0) {
                notes.add("Rerank api invocation failed " + rerankService.failures.get()
                        + " times. Samples ranking value degraded into rank based on score.");
            }

            if (generationEnabled) {
                notes.add("Generation-layer answers and scores are cached by " +
                        "\"question + final context\": pipelines that end up with the same context share one answer," +
                        " which rules out LLM randomness.");
            }

            EvalReport.RunInfo info = new EvalReport.RunInfo(
                    (int) corpusChunks.stream().map(d -> d.getMetadata().get("source")).distinct().count(),
                    corpusChunks.size(), ragProperties.getChunkSize(), ragProperties.getMinChunkSizeChars(),
                    ragProperties.getRetrieveTopK(), ragProperties.getKeywordTopK(), ragProperties.getRrfK(),
                    ragProperties.getRerankTopN(), env.getProperty("spring.ai.openai.embedding.options.model", "?"));

            String report = EvalReport.markdown(info, cases, outcomes, notes, PROD_DEFAULT);
            System.out.println(report);
            writeOutputs(info, cases, outcomes, report);
        } finally {
            cleanup();
        }
    }

    private void writeOutputs(EvalReport.RunInfo info, List<EvalCase> cases,
                              Map<String, List<CaseOutcome>> outcomes, String report) throws Exception {
        Path dir = Path.of("target", "eval");
        Files.createDirectories(dir);
        Files.writeString(dir.resolve("rag-eval-report.md"), report, StandardCharsets.UTF_8);

        long nowNanos = System.currentTimeMillis() * 1_000_000L;
        List<EvalReport.Sample> samples = EvalReport.samples(info, cases, outcomes, nowNanos / 1_000_000_000L);
        Files.writeString(dir.resolve("rag-eval-metrics.otlp.json"),
                OtlpMetricsPusher.toJson(samples, nowNanos, OLTP_INSTANCE), StandardCharsets.UTF_8);
        System.out.println("Report written to: " + dir.resolve("rag-eval-report.md").toAbsolutePath());
        System.out.println("Metrics written to: " + dir.resolve("rag-eval-metrics.otlp.json").toAbsolutePath());

        String endpoint = env.getProperty("eval.otlp-endpoint", DEFAULT_OLTP_ENDPOINT);
        if (!StringUtils.hasText(endpoint) || "off".equalsIgnoreCase(endpoint)) {
            System.out.println("eval.otlp-endpoint=off: metrics are not pushed.");
            return;
        }
        try {
            OtlpMetricsPusher.push(endpoint, samples, nowNanos, OLTP_INSTANCE);
            System.out.println("Metrics pushed to the OTLP receiver " + endpoint
                    + ", dashboards: http://localhost:3000/d/minirag-eval-zh (Chinese), "
                    + "http://localhost:3000/d/minirag-eval-en (English)");
        } catch (Exception e) {
            System.err.println("Metrics not pushed (the eval result is unaffected): connecting to " + endpoint
                    + " failed. To view them on the Grafana dashboards, run `docker compose up -d otel-lgtm` first. Cause: "
                    + e.getMessage());
        }
    }

    private Map<String, List<CaseOutcome>> runAll(List<EvalPipeline> pipelines,
                                                  List<EvalCase> cases, List<Document> corpusChunks,
                                                  ChatModel chatModel, boolean generationEnabled)
            throws Exception {
        AnswerGeneration answerGeneration = null;
        LlmJudge judge = null;
        if (generationEnabled) {
            answerGeneration = new AnswerGeneration(chatModel,
                    new ClassPathResource("prompts/answer-system.st"),
                    new ClassPathResource("prompts/answer-user.st"),
                    ragProperties.getAnswerModel());
            judge = new LlmJudge(chatModel, env.getProperty("eval.judge-model",
                    ragProperties.getAnswerModel()));
        }

        int concurrency = Integer.parseInt(env.getProperty("eval.concurrency", "4"));
        ExecutorService executor = Executors.newFixedThreadPool(Math.max(1, concurrency));
        Map<String, GenerationMetrics.GenerationResult> cache = new ConcurrentHashMap<>();
        Map<String, List<CaseOutcome>> outcomes = new LinkedHashMap<>();

        try {
            for (EvalPipeline pipeline : pipelines) {
                System.out.printf("[Eval] Running pipeline %s (%d cases)%n",
                        pipeline.getName(), cases.size());
                AnswerGeneration generator = answerGeneration;
                LlmJudge llmJudge = judge;

                List<Future<CaseOutcome>> futures = new ArrayList<>();
                for (EvalCase evalCase : cases) {
                    futures.add(executor.submit(() -> runCase(pipeline, evalCase,
                            corpusChunks, generator, llmJudge, cache)));
                }
                List<CaseOutcome> list = new ArrayList<>();
                for (Future<CaseOutcome> future : futures) {
                    list.add(future.get());
                }
                outcomes.put(pipeline.getName(), list);
            }
        } finally {
            executor.shutdown();
        }

        return outcomes;
    }

    private CaseOutcome runCase(EvalPipeline pipeline, EvalCase evalCase,
                                List<Document> corpusChunks, AnswerGeneration generator,
                                LlmJudge llmJudge, Map<String, GenerationMetrics.GenerationResult> cache) {
        EvalPipeline.Retrieval retrieval = pipeline.retrieve(evalCase.query(), FILTER);
        RetrievalMetrics.CaseResult metrics = evalCase.inScope()
                ? RetrievalMetrics.evaluate(evalCase, retrieval.docs(), corpusChunks) : null;

        GenerationMetrics.GenerationResult generationResult = null;
        if (pipeline.generation() && generator != null) {
            String key =
                    evalCase.id() + "|" + retrieval.docs()
                            .stream().map(Document::getId)
                            .collect(Collectors.joining(","));
            generationResult = cache.get(key);
            if (generationResult == null) {
                generationResult = generate(evalCase, retrieval.docs(), generator, llmJudge);
                cache.put(key, generationResult);
            }
        }
        return new CaseOutcome(evalCase, retrieval.rewrittenQuery(), retrieval.docs(),
                metrics, generationResult);
    }

    private GenerationMetrics.GenerationResult generate(EvalCase evalCase,
                                                        List<Document> docs,
                                                        AnswerGeneration generator,
                                                        LlmJudge judge) {
        String answer;
        try {
            answer = generator.generate(evalCase.query(), docs);
        } catch (Exception e) {
            System.err.println("[Eval] Generation failed " + evalCase.id() + ": " + e.getMessage());
            return new GenerationMetrics.GenerationResult(evalCase.inScope(), "(generation " +
                    "failed: " + e.getMessage() + ")", null, null, null);
        }
        String context = docs.isEmpty() ? NO_CONTEXT : docs.stream()
                .map(d -> "[" + d.getMetadata().get("source") + "]" + d.getText())
                .collect(Collectors.joining("\n"));
        GenerationMetrics.Score faithfulness = judge.faithfulness(context, answer);
        GenerationMetrics.Score relevancy = judge.relevancy(evalCase.query(), answer);
        GenerationMetrics.Score correctness = judge.correctness(evalCase.query(),
                evalCase.expectedAnswer(), answer);

        return new GenerationMetrics.GenerationResult(evalCase.inScope(), answer,
                faithfulness, relevancy, correctness);
    }


    private List<EvalPipeline> buildPipelines(ChatModel chatModel,
                                              CountingRerankService rerankService,
                                              boolean geneartionEnabled) {
        VectorStoreDocumentRetriever vector = VectorStoreDocumentRetriever.builder()
                .vectorStore(vectorStore)
                .topK(ragProperties.getRetrieveTopK())
                .build();

        KeywordDocumentRetriever keyword = new KeywordDocumentRetriever(esRepository,
                ragProperties);
        HybridDocumentRetriever hybrid = new HybridDocumentRetriever(vector, keyword,
                ragProperties);

        // Same post-process class; the rerank-enabled switch distinguishes "score
        // truncation" from "real Rerank"
        DocumentPostProcessor scoreTopN = new RerankDocumentPostProcessor(
                rerankService == null ? new CountingRerankService(ragProperties, "") :
                        rerankService, copyProps(false));
        DocumentPostProcessor rerank = rerankService == null ? null :
                new RerankDocumentPostProcessor(rerankService, copyProps(true));
        RewriteQueryTransformer rewrite = chatModel == null ? null : new RewriteQueryTransformer(
                chatModel,
                new ClassPathResource("prompts/rewrite-system.st"),
                new ClassPathResource("prompts/rewrite-user.st"),
                ragProperties.getRewriteModel());

        List<EvalPipeline> list = new ArrayList<>();
        list.add(new EvalPipeline("vector", vector, null, null, false));
        list.add(new EvalPipeline("bm25", keyword, null, null, false));
        list.add(new EvalPipeline("hybrid", hybrid, null, null, geneartionEnabled));
        list.add(new EvalPipeline("hybrid+score-topN", hybrid, null, scoreTopN, geneartionEnabled));

        if (rerank != null) {
            list.add(new EvalPipeline("hybrid+rerank", hybrid, null, rerank,
                    geneartionEnabled));
        }

        if (rewrite != null) {
            list.add(new EvalPipeline("hybrid+rerank", hybrid, null, rerank, geneartionEnabled));
            list.add(new EvalPipeline(PROD_DEFAULT, hybrid, rewrite, scoreTopN, geneartionEnabled));
            if (rerank != null) {
                list.add(new EvalPipeline("rewrite+hybrid+rerank", hybrid, rewrite, rerank,
                        geneartionEnabled));
            }
        }
        return list;
    }

    private List<EvalPipeline> filterPipelines(List<EvalPipeline> all) {
        String filter = env.getProperty("eval.pipelines");
        if (!StringUtils.hasText(filter)) {
            return all;
        }

        List<String> wanted =
                Arrays.stream(filter.split(",")).map(String::trim).filter(s -> !s.isEmpty()).toList();
        List<String> available =
                all.stream().map(EvalPipeline::getName).toList();
        List<String> unknown = wanted.stream().filter(w -> !available.contains(w)).toList();

        if (!unknown.isEmpty()) {
            throw new IllegalArgumentException("eval.pipelines contains unavailable " +
                    "pipelines " + unknown + "; currently available: " + available);
        }
        return all.stream().filter(p -> wanted.contains(p.getName())).toList();
    }

    private int ingestCorpus() throws Exception {
        KnowledgeIngestionService ingestionService =
                new KnowledgeIngestionService(vectorStore, tokenTextSplitter, tika,
                        esRepository);
        Resource[] files =
                new PathMatchingResourcePatternResolver().getResources(CORPUS_PATTERN);
        assertFalse(files.length == 0, "Evaluation dataset is empty " + CORPUS_PATTERN);

        int total = 0;
        for (Resource file : files) {
            total += ingestionService.ingest(new MockMultipartFile("file",
                    file.getFilename(), "text/markdown",
                    file.getContentAsByteArray()), EVAL_KB).getChunkCount();
        }
        esClient().post().uri("/{index}/_refresh", ES_INDEX).retrieve().toBodilessEntity();

        assertEquals(total, esCount(),
                "Chunks number we load from evaluation datasets not match with the chunks " +
                        "ingest to ES, BM25 will not perform correct, please check ES and TK" +
                        " works as expected");
        return total;
    }

    private List<Document> snapshotCorpus(int expected) {
        List<Document> chunks = vectorStore.similaritySearch(SearchRequest.builder()
                .query("employee weather policy")
                .topK(1000)
                .similarityThreshold(0.0)
                .filterExpression(FILTER)
                .build());
        assertEquals(expected, chunks.size(),
                "Vector queried total chunk number not match with loaded evaluation datasets" +
                        " chunks number ");
        return chunks;
    }

    /**
     * Verifies the gold annotations: ever in-scope case must match at least one relevant
     * chunk among the ingested chunks (same source file, and the chunk text contains one of
     * the evidence phrases; see {@link EvalCase#isRelevant}).
     * <p>
     * The annotations are the ground truth for the retrieval metrics (Hit@K, Recall@K, MRR)
     * . If the case's annotation matches no chunk in the corpus, its hit and recall are
     * always 0. That reflects a flaw in the eval set, not in retrieval, and makes the
     * metrics meaningless. So this runs before any pipeline.
     */
    private void verifyGoldAnnotations(List<EvalCase> cases, List<Document> corpusChunks) {
        List<String> broken = cases.stream()
                .filter(EvalCase::inScope)
                .filter(c -> corpusChunks.stream().noneMatch(c::isRelevant))
                .map(c -> c.id() + " | " + c.query())
                .toList();
        if (!broken.isEmpty()) {
            throw new IllegalStateException("Samples below cannot be found in corpus chunks," +
                    " please mark them: \n " + String.join("\n ", broken));
        }
    }

    private List<EvalCase> loadDataset() throws Exception {
        try (InputStream in = new ClassPathResource(DATASET).getInputStream();
             Reader reader = new InputStreamReader(in, StandardCharsets.UTF_8);
        ) {
            return gson.fromJson(reader, CASE_LIST_TYPE);
        }
    }

    private void cleanup() {
        try {
            vectorStore.delete(FILTER);
        } catch (Exception e) {
            System.err.println("Failed to clean data in vector db" + e.getMessage());
        }

        try {
            esClient().post()
                    .uri("/{index}/_delete_by_query?refresh=true", ES_INDEX)
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(gson.toJson(esKbQuery()))
                    .retrieve()
                    .toBodilessEntity();
        } catch (Exception e) {
            System.err.println("Failed to clean evaluation datasets in ES: " + e.getMessage());
        }
    }

    private long esCount() {
        String response = esClient().post()
                .uri("/{index}/_count", ES_INDEX)
                .contentType(MediaType.APPLICATION_JSON)
                .body(gson.toJson(esKbQuery()))
                .retrieve()
                .body(String.class);
        Map<String, Object> result = gson.fromJson(response, MAP_TYPE);
        return ((Number) result.get("count")).longValue();
    }

    private Map<String, Object> esKbQuery() {
        return Map.of("query", Map.of("term", Map.of("kb", EVAL_KB)));
    }

    private RestClient esClient() {
        return RestClient.builder().baseUrl(ragProperties.getEsUrl()).build();
    }

    /**
     * A RerankService that counts failures. When Rerank fails, the post-processor quietly
     * degrades to score ordering; without counting, the metrics of the Rerank pipelines
     * would silently turn into "score truncation" metrics.
     */
    static class CountingRerankService extends RerankService {
        final AtomicInteger failures = new AtomicInteger();

        CountingRerankService(RAGProperties props, String apiKey) {
            super(props, apiKey);
        }

        @Override
        public List<RerankItem> rerank(String query, List<String> documents, int topN) {
            try {
                return super.rerank(query, documents, topN);
            } catch (RuntimeException e) {
                failures.incrementAndGet();
                throw e;
            }
        }
    }

    private CountingRerankService buildRerankService() {
        String apiKey = env.getProperty("eval.rerank-api-key", env.getProperty("spring.ai" +
                ".openai.api-key", ""));
        if (!StringUtils.hasText(ragProperties.getRerankModel())
                || !StringUtils.hasText(ragProperties.getRerankEndpoint())
                || !StringUtils.hasText(apiKey)) {
            return null;
        }
        return new CountingRerankService(ragProperties, apiKey);
    }

    private RAGProperties copyProps(boolean rerankEnabled) {
        RAGProperties copy = new RAGProperties();
        BeanUtils.copyProperties(ragProperties, copy);
        copy.setRerankEnabled(rerankEnabled);
        return copy;
    }

    private void preflight(ChatModel chatModel) {
        try {
            chatModel.call("Reply with OK");
        } catch (Exception e) {
            throw new IllegalStateException("The chat model is unavailable; check DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_CHAT_MODEL: "
                    + e.getMessage(), e);
        }
    }
}
