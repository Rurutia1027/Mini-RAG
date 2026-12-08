package com.tus.ai.minirag.evaluator.offline;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.tus.ai.minirag.evaluator.offline.EvalReport.Sample;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Pushes the evaluation metrics to an OpenTelemetry Collector over OTLP/HTTP (JSON encoding).
 * <p>
 * The offline evaluation is a batch job that exits when it finishes, so Prometheus' pull model cannot scrape
 * it. Instead the metrics are pushed once at the end of the run: the {@code otel-lgtm} container in
 * docker-compose (Collector + Prometheus + Grafana in one image) stores them in Prometheus, and the
 * provisioned Grafana dashboards show the latest result and the trend across runs.
 * Only the JDK's built-in HttpClient is used, so no OpenTelemetry SDK dependency is needed.
 * <p>
 * All metrics are gauges and deliberately have no unit: Prometheus appends a suffix to the metric name based
 * on the unit, and leaving it unset keeps the names unchanged.
 */
public final class OtlpMetricsPusher {

    public static final String SERVICE_NAME = "minirag-eval";

    private static final Gson GSON = new Gson();

    private OtlpMetricsPusher() {
    }

    /**
     * Builds the OTLP ExportMetricsServiceRequest (JSON form).
     *
     * @param timeUnixNanos timestamp of this batch of data points, in nanoseconds
     * @param instanceId    written to service.instance.id; a fixed value keeps repeated runs on the same time series
     */
    public static String toJson(List<Sample> samples, long timeUnixNanos, String instanceId) {
        // Samples with the same name go under one metric, each with its own attributes
        Map<String, JsonArray> pointsByName = new LinkedHashMap<>();
        for (Sample sample : samples) {
            JsonObject point = new JsonObject();
            point.add("attributes", attributes(sample.labels()));
            point.addProperty("timeUnixNano", String.valueOf(timeUnixNanos));
            point.addProperty("asDouble", sample.value());
            pointsByName.computeIfAbsent(sample.name(), k -> new JsonArray()).add(point);
        }

        JsonArray metrics = new JsonArray();
        pointsByName.forEach((name, points) -> {
            JsonObject gauge = new JsonObject();
            gauge.add("dataPoints", points);
            JsonObject metric = new JsonObject();
            metric.addProperty("name", name);
            metric.add("gauge", gauge);
            metrics.add(metric);
        });

        JsonObject scope = new JsonObject();
        scope.addProperty("name", "minirag.evaluator");
        JsonObject scopeMetrics = new JsonObject();
        scopeMetrics.add("scope", scope);
        scopeMetrics.add("metrics", metrics);

        JsonObject resource = new JsonObject();
        resource.add("attributes", attributes(Map.of(
                "service.name", SERVICE_NAME,
                "service.instance.id", instanceId)));
        JsonObject resourceMetrics = new JsonObject();
        resourceMetrics.add("resource", resource);
        resourceMetrics.add("scopeMetrics", array(scopeMetrics));

        JsonObject root = new JsonObject();
        root.add("resourceMetrics", array(resourceMetrics));
        return GSON.toJson(root);
    }

    /**
     * Pushes to {@code {endpoint}/v1/metrics}. The endpoint is the OTLP/HTTP base address, for example
     * {@code http://localhost:4318}.
     */
    public static void push(String endpoint, List<Sample> samples, long timeUnixNanos, String instanceId)
            throws IOException, InterruptedException {
        String base = endpoint.endsWith("/") ? endpoint.substring(0, endpoint.length() - 1) : endpoint;
        HttpRequest request = HttpRequest.newBuilder(URI.create(base + "/v1/metrics"))
                .timeout(Duration.ofSeconds(10))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(toJson(samples, timeUnixNanos, instanceId), StandardCharsets.UTF_8))
                .build();
        HttpResponse<String> response = HttpClient.newHttpClient()
                .send(request, HttpResponse.BodyHandlers.ofString());
        if (response.statusCode() / 100 != 2) {
            throw new IOException("The OTLP receiver returned " + response.statusCode() + ": " + response.body());
        }
    }

    private static JsonArray attributes(Map<String, String> labels) {
        JsonArray array = new JsonArray();
        labels.entrySet().stream().sorted(Map.Entry.comparingByKey()).forEach(entry -> {
            JsonObject value = new JsonObject();
            value.addProperty("stringValue", entry.getValue());
            JsonObject attribute = new JsonObject();
            attribute.addProperty("key", entry.getKey());
            attribute.add("value", value);
            array.add(attribute);
        });
        return array;
    }

    private static JsonArray array(JsonObject element) {
        JsonArray array = new JsonArray();
        array.add(element);
        return array;
    }
}
