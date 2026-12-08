package com.tus.ai.minirag.evaluator.offline;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.PromptTemplate;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.generation.augmentation.ContextualQueryAugmenter;
import org.springframework.core.io.Resource;
import org.springframework.util.StringUtils;

import java.util.List;

public class AnswerGeneration {
    private final ChatClient chatClient;
    private final ContextualQueryAugmenter augmenter;
    private final String answerModel;

    public AnswerGeneration(ChatModel chatModel, Resource answerSystemPrompt,
                            Resource answerUserPrompt, String answerModel) {
        this.chatClient =
                ChatClient.builder(chatModel).defaultSystem(answerSystemPrompt).build();
        this.augmenter = ContextualQueryAugmenter.builder()
                .promptTemplate(new PromptTemplate(answerUserPrompt))
                .allowEmptyContext(true)
                .build();
        this.answerModel = answerModel;
    }

    public String generate(String question, List<Document> docs) {
        Query augmented = augmenter.augment(new Query(question), docs);
        ChatClient.ChatClientRequestSpec spec = chatClient.prompt().user(augmented.text());
        if (StringUtils.hasText(answerModel)) {
            spec.options(ChatOptions.builder().model(answerModel).build());
        }
        String answer = spec.call().content();
        return answer;
    }
}
