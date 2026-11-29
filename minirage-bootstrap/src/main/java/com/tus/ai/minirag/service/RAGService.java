package com.tus.ai.minirag.service;

import cn.hutool.core.collection.CollUtil;
import com.tus.ai.minirag.config.RAGProperties;
import com.tus.ai.minirag.model.RAGRequest;
import com.tus.ai.minirag.service.rag.ChatResponseUtils;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.memory.ChatMemory;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.advisor.RetrievalAugmentationAdvisor;
import org.springframework.ai.rag.retrieval.search.VectorStoreDocumentRetriever;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.Resource;
import org.springframework.core.task.TaskExecutor;
import org.springframework.stereotype.Service;
import org.springframework.util.StringUtils;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;

@Slf4j
@Service
public class RAGService {
    private final ChatClient chatClient;
    private final ChatClient titleClient;
    private final RAGProperties ragProperties;
    private final Resource titleSystemPrompt;
    private final Resource titleUserPrompt;
    private final TaskExecutor taskExecutor;
    private final SuggestionService suggestionService;

    public RAGService(ChatClient chatClient, ChatModel chatModel, RAGProperties ragProperties,
                      @Value("classpath:/prompts/title-system.st")
                      Resource titleSystemPrompt,
                      @Value("classpath:/prompts/title-user.st")
                      Resource titleUserPrompt,
                      @Qualifier("ragTaskExecutor")
                      TaskExecutor taskExecutor,
                      SuggestionService suggestionService) {
        this.chatClient = chatClient;
        this.titleClient = ChatClient.builder(chatModel).build();
        this.ragProperties = ragProperties;
        this.titleSystemPrompt = titleSystemPrompt;
        this.titleUserPrompt = titleUserPrompt;
        this.taskExecutor = taskExecutor;
        this.suggestionService = suggestionService;
    }

    public SseEmitter streamChat(RAGRequest request) {
        SseEmitter emitter = new SseEmitter(180000L);
        boolean newSession = !StringUtils.hasText(request.getSessionId());
        String sessionId = newSession
                ? UUID.randomUUID().toString()
                : request.getSessionId();

        log.info("[RAG] sessionId={}, newSession={}, rawSessionId=[{}]",
                sessionId, newSession, request.getSessionId());

        taskExecutor.execute(() -> {
            try {
                sendEvent(emitter, "meta", Map.of("sessionId", sessionId));

                // new session: title will be generated async
                if (newSession) {
                    CompletableFuture.supplyAsync(()
                                    -> generateTitle(request.getQuestion()), taskExecutor)
                            .thenAccept(title -> {
                                log.info("[RAG] new session title: {}", title);
                                sendEvent(emitter, "title", Map.of("sessionTitle", title));
                            });
                }

                CompletableFuture<List<String>> suggestionsFuture = CompletableFuture
                        .supplyAsync(() -> suggestionService.generate(request.getQuestion(),
                                request.getKb()), taskExecutor);
                List<Document> sources = streamAnswer(request.getQuestion(), request.getKb()
                        , sessionId, token -> sendEvent(emitter, "token", token));
                pushSources(emitter, sources);
                pushSuggestions(emitter, suggestionsFuture);
                sendEvent(emitter, "done", "[DONE]");
                emitter.complete();
            } catch (RuntimeException ex) {
                if (ex.getCause() instanceof IOException) {
                    return;
                }
                try {
                    sendEvent(emitter, "error", ex.getMessage() == null ? "stream error" :
                            ex.getMessage());
                } catch (Exception e) {
                }
                emitter.completeWithError(ex);
            }
        });
        return emitter;
    }

    private void pushSources(SseEmitter emitter, List<Document> sources) {
        if (!sources.isEmpty()) {
            LinkedHashMap<String, Map<String, Object>> grouped = new LinkedHashMap<>();
            for (Document doc : sources) {
                String fileName = String.valueOf(doc.getMetadata().getOrDefault("source",
                        "Unknown source"));
                grouped.computeIfAbsent(fileName, k -> {
                    Map<String, Object> item = new LinkedHashMap<>();
                    item.put("source", fileName);
                    item.put("kb", String.valueOf(doc.getMetadata().getOrDefault("kb", "")));
                    item.put("chunkCount", 0);
                    return item;
                });
                grouped.get(fileName).merge("chunkCount", 1, (a, b) -> (int) a + (int) b);
            }
            sendEvent(emitter, "sources", Map.of("documents", List.copyOf(grouped.values())));
        }
    }

    public List<Document> streamAnswer(String question, String kb, String sessionId,
                                       Consumer<String> tokenConsumer) {
        List<Document> sources = new ArrayList<>();
        try {
            long startTime = System.currentTimeMillis();
            log.info("[RAG] original question: {}", question);

            ChatClient.ChatClientRequestSpec requestSpec = chatClient.prompt()
                    .user(question);

            requestSpec.advisors(spec -> spec.param(ChatMemory.CONVERSATION_ID, sessionId));
            if (StringUtils.hasText(kb)) {
                requestSpec.advisors(spec -> spec.param(
                        VectorStoreDocumentRetriever.FILTER_EXPRESSION,
                        "kb == '" + escapeForFilter(kb) + "'"));
            }

            if (StringUtils.hasText(ragProperties.getAnswerModel())) {
                requestSpec.options(ChatOptions.builder()
                        .model(ragProperties.getAnswerModel())
                        .build());
            }

            log.info("[RAG] begin invoke LLM in streaming mode ...");
            long llmStartTime = System.currentTimeMillis();

            requestSpec.stream().chatClientResponse().toStream().forEach(chunk -> {
                if (CollUtil.isEmpty(sources)) {
                    @SuppressWarnings("unchecked")
                    List<Document> docs = (List<Document>) chunk.context()
                            .get(RetrievalAugmentationAdvisor.DOCUMENT_CONTEXT);

                    if (CollUtil.isNotEmpty(docs)) {
                        sources.addAll(docs);
                    }
                }
                String token = ChatResponseUtils.extractText(chunk);
                if (StringUtils.hasText(token)) {
                    tokenConsumer.accept(token);
                }
            });

            log.info("[RAG] LLM streaming finish ({}ms, total: {}ms)",
                    System.currentTimeMillis() - llmStartTime,
                    System.currentTimeMillis() - startTime);
        } catch (RuntimeException e) {
            if (e.getCause() instanceof IOException) {
                throw e;
            }
            log.error("[RAG] answer wrong", e);
            tokenConsumer.accept("Error while answering: " + e.getMessage());
        }

        return sources;
    }

    private void pushSuggestions(SseEmitter emitter,
                                 CompletableFuture<List<String>> suggestionsFuture) {
        List<String> suggestions;
        try {
            suggestions = suggestionsFuture.get(15, TimeUnit.SECONDS);
        } catch (Exception e) {
            log.warn("[RAG] failed to fetch recommended question: {}", e.getMessage());
            suggestions = List.of();
        }

        if (suggestions.isEmpty()) {
            sendEvent(emitter, "suggestions", Map.of("fallback", "No suggested questions"));
        } else {
            log.info("[RAG] suggested question: {}", suggestions);
            sendEvent(emitter, "suggestions", Map.of("questions", suggestions));
        }
    }

    private void sendEvent(SseEmitter emitter, String event, Object data) {
        try {
            emitter.send(SseEmitter.event().name(event).data(data));
        } catch (IOException e) {
            log.info("[SSE] Client already disconnect, stop sending");
            throw new RuntimeException(e);
        }
    }

    private String escapeForFilter(String kb) {
        return kb.replace("'", "\\'");
    }

    private String generateTitle(String question) {
        try {
            ChatClientResponse response = titleClient.prompt()
                    .system(system -> system.text(titleSystemPrompt))
                    .user(user -> user.text(titleUserPrompt).param("question", question))
                    .options(ChatOptions.builder()
                            .temperature(0.0)
                            .maxTokens(32)
                            .build())
                    .call()
                    .chatClientResponse();

            String title = ChatResponseUtils.extractText(response);
            return StringUtils.hasText(title) ? title.trim() : question;
        } catch (Exception e) {
            log.warn("Session title generation failed, return back to quesiton: {}",
                    e.getMessage());
            return question;
        }
    }
}
