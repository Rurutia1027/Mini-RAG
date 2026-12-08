
# Mini-RAG | [![CI](https://github.com/Rurutia1027/Mini-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/Rurutia1027/Mini-RAG/actions/workflows/ci.yml)

A small RAG app for an internal knowledge base. Upload a document, then ask questions against a named knowledge base. The answer streams back.

One question runs in two stages: indexing, then answering.

## Indexing

1. **Ingest.** Upload a DOC, DOCX, PDF, or MD file. Apache Tika extracts the text.
2. **Chunk.** The text is split into token chunks. Each chunk keeps the knowledge-base name `kb`, the file name, and its chunk index.
3. **Embedding.** Each chunk is embedded with Bailian's `text-embedding-v4` (1024 dimensions). The question uses the same model later, so both vectors sit in one space. Chat uses DeepSeek. Rerank is initialized but stays out of the request path.
4. **Index.** Vectors go into PgVector and are compared by cosine distance. The text is also stored in Elasticsearch for keyword search. `kb` is metadata on each chunk, so one database can hold several knowledge bases.

## Answering

5. **Retrieval.** The question is rewritten for search, then embedded with the same model. Vector search and Elasticsearch keyword search run together, and the results are merged.
6. **Conversation.** The chat model writes a streamed answer from those passages and keeps the session. Weather and exchange-rate questions call MCP tools. The tool result goes back to the model, which writes the final answer.


<img width="1588" height="780" alt="Screenshot 2026-12-01 at 20 49 40" src="https://github.com/user-attachments/assets/b4414b56-ffaf-4f8b-9d38-00fdae48da0f" />

<img width="1440" height="797" alt="Screenshot 2026-12-01 at 20 49 32" src="https://github.com/user-attachments/assets/2338cdfe-bb1f-4145-baa1-953355802b45" />


## Evaluation Dashboard 
<img width="1793" height="964" alt="Screenshot 2026-12-08 at 18 40 18" src="https://github.com/user-attachments/assets/115f0102-3d1c-4776-803d-5a4182ffb0fe" />



