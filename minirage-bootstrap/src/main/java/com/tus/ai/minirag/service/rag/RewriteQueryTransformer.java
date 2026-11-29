package com.tus.ai.minirag.service.rag;

import jakarta.validation.constraints.NotNull;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.preretrieval.query.transformation.QueryTransformer;
import org.springframework.core.io.Resource;
import org.springframework.util.StringUtils;

@Slf4j
public class RewriteQueryTransformer implements QueryTransformer {
    private static final int REWRITE_MAX_TOKENS = 64;

    private final ChatClient chatClient;
    private final Resource rewriteSystemPrompt;
    private final Resource rewriteUserPrompt;
    private final String rewriteModel;

    public RewriteQueryTransformer(ChatModel chatModel,
                                   Resource rewriteSystemPrompt,
                                   Resource rewriteUserPrompt,
                                   String rewriteModel) {
        this.chatClient = ChatClient.builder(chatModel).build();
        this.rewriteSystemPrompt = rewriteSystemPrompt;
        this.rewriteUserPrompt = rewriteUserPrompt;
        this.rewriteModel = rewriteModel;
    }

    @Override
    public @NotNull Query transform(Query query) {
        String rewritten = rewrite(query.text());
        return query.mutate().text(rewritten).build();
    }

    private String rewrite(String question) {
        if (!StringUtils.hasText(question)) {
            return question;
        }

        try {
            ChatClientResponse response = chatClient.prompt()
                    .system(system -> system.text(rewriteSystemPrompt))
                    .user(user -> user.text(rewriteUserPrompt)
                            .param("question", question))
                    .options(rewriteOptions())
                    .call()
                    .chatClientResponse();

            String rewrite = ChatResponseUtils.extractText(response);
            String finalRewrite = StringUtils.hasText(rewrite) ? rewrite.trim() : question;
            log.info("Question rewrite: {}", finalRewrite);
            return finalRewrite;
        } catch (Exception e) {
            log.warn("Failed to rewrite question, return back to original question: {}",
                    e.getMessage());
            return question;
        }
    }

    private ChatOptions rewriteOptions() {
        ChatOptions.Builder builder = ChatOptions.builder()
                .temperature(0.0)
                .maxTokens(REWRITE_MAX_TOKENS);
        if (StringUtils.hasText(rewriteModel)) {
            builder.model(rewriteModel);
        }
        return builder.build();
    }
}
