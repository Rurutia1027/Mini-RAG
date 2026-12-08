package com.tus.ai.minirag.evaluator.offline;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.util.StringUtils;

public class LlmJudge {
    private static final int MAX_ATTEMPTS = 2;

    private final ChatClient chatClient;
    private final String judgeModel;

    public LlmJudge(ChatModel chatModel, String judgeModel) {
        this.chatClient = ChatClient.builder(chatModel).build();
        this.judgeModel = judgeModel;
    }

    public GenerationMetrics.Score faithfulness(String context, String answer) {
        String prompt = """
                You are a professional RAG system evaluator. Your task is to assess whether the model's answer is faithful to the content of the given reference documents.
                
                Scoring criteria:
                - 5: The answer is based entirely on the reference documents and adds no information that is not in them
                - 4: The answer is largely based on the reference documents, with a few reasonable inferences that do not affect accuracy
                - 3: The answer is partly based on the reference documents but adds some information that is not in them
                - 2: The answer contains a lot of information that is not in the documents, with clear fabrication
                - 1: The answer seriously contradicts the reference documents or is largely fabricated
                
                Special note: if the model explicitly says the evidence is insufficient / nothing was found in the knowledge base, and the reference documents really are insufficient to answer the question, treat it as fully faithful (5).
                
                Reference document content:
                %s
                
                Model's answer:
                %s
                
                Output the result strictly in the following JSON format and nothing else:
                {"score": <integer 1-5>, "label": "<faithful/partially_faithful/unfaithful>", "reason": "<brief explanation of the score>"}
                """.formatted(context, answer);
        return judge(prompt);
    }

    public GenerationMetrics.Score relevancy(String query, String answer) {
        String prompt = """
                You are a professional RAG system evaluator. Your task is to assess whether the model's answer actually answers the user's question.
                
                Scoring criteria:
                - 5: Answers the user's question directly and completely
                - 4: Answers the user's question, but is not fully complete or includes extra information
                - 3: Partially answers the user's question but misses key information
                - 2: The answer is related to the question but does not really answer it
                - 1: The answer is completely unrelated to the user's question
                
                Special note: if the question itself is outside the scope of the knowledge base, a polite statement from the model that the knowledge base does not provide enough evidence is an appropriate response and can score 4 or above.
                
                User question:
                %s
                
                Model's answer:
                %s
                
                Output the result strictly in the following JSON format and nothing else:
                {"score": <integer 1-5>, "label": "<relevant/partially_relevant/irrelevant>", "reason": "<brief explanation of the score>"}
                """.formatted(query, answer);

        return judge(prompt);
    }

    public GenerationMetrics.Score correctness(String query, String expectedAnswer,
                                               String actualAnswer) {
        String prompt = """
                You are a professional RAG system evaluator. Your task is to assess whether the model's answer is correct.
                
                Scoring criteria:
                - 5: The answer has exactly the same meaning as the reference answer
                - 4: The answer is largely consistent with the reference answer; the core information is correct and only minor details differ
                - 3: The answer is partly correct but omits or gets some important information wrong
                - 2: The answer contains some correct information, but its main conclusion is wrong
                - 1: The answer is completely inconsistent with the reference answer
                
                Special note: if the reference answer is a refusal such as "the knowledge base does not provide enough evidence", the model refusing in the same way scores 5; if the model fabricates a specific answer, it scores 1.
                
                User question:
                %s
                
                Reference answer:
                %s
                
                Model's answer:
                %s
                
                Output the result strictly in the following JSON format and nothing else:
                {"score": <integer 1-5>, "label": "<correct/partially_correct/incorrect>", "reason": "<brief explanation of the score>"}
                """.formatted(query, expectedAnswer, actualAnswer);
        return judge(prompt);
    }

    private GenerationMetrics.Score judge(String prompt) {
        for (int attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
            try {
                ChatOptions.Builder options = ChatOptions.builder().temperature(0.0).maxTokens(300);
                if (StringUtils.hasText(judgeModel)) {
                    options.model(judgeModel);
                }
                String content = chatClient.prompt()
                        .user(prompt)
                        .options(options.build())
                        .call()
                        .content();
                GenerationMetrics.Score score = parseScore(content);
                if (score != null) {
                    return score;
                }
                System.err.println("[Judge] No. " + attempt + " unparsable judge output: " + content);
            } catch (Exception e) {
                System.err.println("[Judge] No. " + attempt + " evaluation failed: " + e.getMessage());
            }
        }
        return null;
    }

    static GenerationMetrics.Score parseScore(String content) {
        if (content == null) {
            return null;
        }

        int start = content.indexOf("{");
        int end = content.lastIndexOf("}");
        if (start < 0 || end <= start) {
            return null;
        }

        try {
            JsonObject json =
                    JsonParser.parseString(content.substring(start, end + 1)).getAsJsonObject();
            if (!json.has("score") || !json.get("score").isJsonPrimitive()) {
                return null;
            }
            int score = json.get("score").getAsInt();
            if (score < 1 || score > 5) {
                return null;
            }

            String label = json.has("label") ? json.get("label").getAsString() : "";
            String reason = json.has("reason") ? json.get("reason").getAsString() : "";
            return new GenerationMetrics.Score(score, label, reason);
        } catch (Exception e) {
            return null;
        }
    }
}
