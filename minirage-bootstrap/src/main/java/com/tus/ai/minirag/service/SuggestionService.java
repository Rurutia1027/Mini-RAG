package com.tus.ai.minirag.service;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.tus.ai.minirag.config.RAGProperties;
import com.tus.ai.minirag.service.rag.ChatResponseUtils;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.document.Document;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.Resource;
import org.springframework.stereotype.Service;
import org.springframework.util.StringUtils;

import java.util.Arrays;
import java.util.List;
import java.util.stream.Collectors;

@Slf4j
@Service
public class SuggestionService {
    private final ChatClient suggestionsClient;
    private final VectorStore vectorStore;
    private final ToolCallback[] toolCallbacks;
    private final RAGProperties ragProperties;
    private final Resource systemPrompt;
    private final Resource userPrompt;
    private final ObjectMapper objectMapper = new ObjectMapper();

    public SuggestionService(ChatModel chatModel, VectorStore vectorStore,
                             ToolCallback[] toolCallbacks,
                             RAGProperties ragProperties,
                             @Value("classpath:/prompts/suggestions-system.st") Resource systemPrompt,
                             @Value("classpath:/prompts/suggestions-user.st") Resource userPrompt) {
        this.suggestionsClient = ChatClient.builder(chatModel).build();
        this.vectorStore = vectorStore;
        this.toolCallbacks = toolCallbacks;
        this.ragProperties = ragProperties;
        this.systemPrompt = systemPrompt;
        this.userPrompt = userPrompt;
    }

    public List<String> generate(String question, String kb) {
        try {
            // 1. independent vector retrieving, fetch associated docs
            SearchRequest.Builder searchBuilder = SearchRequest.builder()
                    .query(question)
                    .topK(ragProperties.getRetrieveTopK());
            if (StringUtils.hasText(kb)) {
                searchBuilder.filterExpression("kb == '" + escapeForFilter(kb) + "'");
            }

            List<Document> documents = vectorStore.similaritySearch(searchBuilder.build());

            String docContext = documents.stream()
                    .map(Document::getText)
                    .collect(Collectors.joining("\n---\n"));

            // 2. collect MCP tools descriptions
            String toolDesc = Arrays.stream(toolCallbacks)
                    .map(tc -> tc.getToolDefinition().name() + ":" + tc.getToolDefinition().description())
                    .collect(Collectors.joining("\n"));
            if (!StringUtils.hasText(docContext) && !StringUtils.hasText(toolDesc)) {
                return List.of();
            }

            // 3. invoke LLM generate questions
            ChatClientResponse response = suggestionsClient.prompt()
                    .system(system -> system.text(systemPrompt))
                    .user(user -> user.text(userPrompt)
                            .param("question", question)
                            .param("retrievedDocuments", formatSection("Reference documents", docContext))
                            .param("toolDescriptions", formatSection("Available tools", toolDesc)))
                    .options(ChatOptions.builder().temperature(0.7).maxTokens(256).build())
                    .call()
                    .chatClientResponse();

            String result = ChatResponseUtils.extractText(response);
            if (!StringUtils.hasText(result)) {
                return List.of();
            }

            // 4. parser json array
            return parseJsonArray(result.trim());
        } catch (Exception ex) {
            log.warn("[Suggestions] failed to genearte question: {}", ex.getMessage());
            return List.of();
        }
    }

    private List<String> parseJsonArray(String text) {
        try {
            int start = text.indexOf('[');
            int end = text.lastIndexOf(']');
            if (start < 0 || end < 0 || end <= start) {
                return List.of();
            }

            String jsonArray = text.substring(start, end + 1);
            return objectMapper.readValue(jsonArray, new TypeReference<>() {
            });
        } catch (Exception ex) {
            log.warn("[Suggestions] failed to parse JSON: {}", ex.getMessage());
            return List.of();
        }
    }

    private String formatSection(String label, String content) {
        return StringUtils.hasText(content) ? "[" + label + "]\n" + content : "";
    }

    private String escapeForFilter(String kb) {
        return kb.replace("'", "\\'");
    }
}
