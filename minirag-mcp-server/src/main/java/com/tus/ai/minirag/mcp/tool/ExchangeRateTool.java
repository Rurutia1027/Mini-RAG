package com.tus.ai.minirag.mcp.tool;

import lombok.extern.slf4j.Slf4j;
import org.springaicommunity.mcp.annotation.McpTool;
import org.springaicommunity.mcp.annotation.McpToolParam;
import org.springframework.stereotype.Component;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.util.HashMap;
import java.util.Map;

@Slf4j
@Component
public class ExchangeRateTool {
    private static final Map<String, BigDecimal> EXCHANGE_RATES = new HashMap<>();

    static {
        EXCHANGE_RATES.put("CNY", BigDecimal.ONE);           // RMB
        EXCHANGE_RATES.put("USD", new BigDecimal("0.14"));   // USD
        EXCHANGE_RATES.put("EUR", new BigDecimal("0.13"));   // EUR
        EXCHANGE_RATES.put("GBP", new BigDecimal("0.11"));   // GBP
        EXCHANGE_RATES.put("JPY", new BigDecimal("21.50"));  // JPY
        EXCHANGE_RATES.put("HKD", new BigDecimal("1.09"));   // HKD
        EXCHANGE_RATES.put("KRW", new BigDecimal("192.50")); // KRW
    }

    @McpTool(
            name = "queryExchangeRate",
            description = "Check currency exchange rates; supports conversions between currencies including the Chinese Yuan, US Dollar, Euro, British Pound, Japanese Yen, Hong Kong Dollar, South Korean Won, and more."
    )
    public Response queryExchangeRate(
            @McpToolParam(description = "") String from,
            @McpToolParam(description = "") String to,
            @McpToolParam(required = false, description = "")
            BigDecimal amount
    ) {
        log.info("Query rate: {} -> {}", from, to);
        String fromUpper = from.toUpperCase();
        String toUpper = to.toUpperCase();
        BigDecimal queryAmount = amount != null ? amount : BigDecimal.ONE;

        if (!EXCHANGE_RATES.containsKey(fromUpper)) {
            return new Response("error", "Not support type: " + from,
                    null, null, null, null);
        }

        if (!EXCHANGE_RATES.containsKey(toUpper)) {
            return new Response("error", "Not support type: " + to,
                    null, null, null, null);
        }

        BigDecimal fromRate = EXCHANGE_RATES.get(fromUpper);
        BigDecimal toRate = EXCHANGE_RATES.get(toUpper);
        BigDecimal rate = toRate.divide(fromRate, 6, RoundingMode.HALF_UP);
        BigDecimal result = queryAmount.multiply(rate).setScale(2, RoundingMode.HALF_UP);

        String message = String.format("%s %s = %s %s (Rate: 1 %s = %s %s)",
                queryAmount, fromUpper, result, toUpper, fromUpper, rate.setScale(4,
                        RoundingMode.HALF_UP), toUpper);

        return new Response("success", message, fromUpper, toUpper, rate, result);
    }

    public record Response(
            String status,
            String message,
            String from,
            String to,
            BigDecimal rate,
            BigDecimal result
    ) {
    }
}
