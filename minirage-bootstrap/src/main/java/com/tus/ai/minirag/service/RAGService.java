package com.tus.ai.minirag.service;

import com.tus.ai.minirag.config.RAGProperties;
import com.tus.ai.minirag.model.RAGRequest;
import com.tus.ai.minirag.service.rag.ChatResponseUtils;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.task.TaskExecutor;
import org.springframework.stereotype.Service;
import org.springframework.util.StringUtils;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

import javax.swing.text.Document;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;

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

    public RAGService(ChatClient chatClient, ChatClient titleClient, RAGProperties ragProperties,
                      @Value("classpath:/prompts/title-system.st")
                      Resource titleSystemPrompt,
                      @Value("classpath:/prompts/title-user.st")
                      Resource titleUserPrompt,
                      @Qualifier("ragTaskExecutor")
                      TaskExecutor taskExecutor,
                      SuggestionService suggestionService) {
        this.chatClient = chatClient;
        this.titleClient = titleClient;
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

    private String escapeForFilter(String kb) {
        return kb.replace("'", "\\'");
    }

    private String generateTitle(String question) {
        try {
            ChatClientResponse response = titleClient.prompt()
                    .system(system -> system.text(titleSystemPrompt))
                    .user(user -> user.text(titleSystemPrompt).param("question", question))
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
