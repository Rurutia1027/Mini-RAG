FROM docker.elastic.co/elasticsearch/elasticsearch:8.17.10

# Must match the Elasticsearch version. Provides the ik_smart analyzer
# used by app.rag.es-analyzer.
RUN bin/elasticsearch-plugin install --batch \
    https://get.infini.cloud/elasticsearch/analysis-ik/8.17.10
