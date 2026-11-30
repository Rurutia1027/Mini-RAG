package com.tus.ai.minirag.config;

import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import lombok.Getter;
import lombok.Setter;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.validation.annotation.Validated;

@Setter
@Getter
@Validated
@ConfigurationProperties(prefix = "app.rag")
public class RAGProperties {
    private String rewriteModel;
    private String answerModel;
    private String rerankModel;
    private String rerankEndpoint;
    /**
     * Bailian key sent to the rerank endpoint. No separate key is required:
     * {@code app.rag.rerank-api-key} defaults to {@code DASHSCOPE_API_KEY}.
     * Set {@code RERANK_API_KEY} only when rerank should use a different key.
     */
    private String rerankApiKey;
    private boolean rerankEnabled = false;

    @Min(1)
    @Max(100)
    private Integer retrieveTopK;

    @Min(1)
    @Max(100)
    private Integer rerankTopN;

    @Min(128)
    @Max(1024000)
    private Integer rerankMaxDocumentChars;

    @Min(128)
    @Max(4000)
    private Integer chunkSize;

    @Min(32)
    @Max(1000)
    private Integer minChunkSizeChars;

    @Min(1)
    @Max(100)
    private Integer minChunkLengthToEmbed;

    @Min(1)
    @Max(10000)
    private Integer maxNumChunks;

    @Min(2)
    @Max(100)
    private Integer memoryMaxMessages = 20;

    @Min(1)
    @Max(100)
    private Integer keywordTopK = 8;

    @Min(1)
    @Max(200)
    private Integer rrfK = 60;

    private String esAnalyzer = "standard";

    private String esUrl = "http://localhost:9200";
}
