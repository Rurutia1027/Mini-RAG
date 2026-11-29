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
            description = "Convert an amount between currencies. Supported codes: CNY, USD, EUR, GBP, JPY, HKD, KRW."
    )
    public Response queryExchangeRate(
            @McpToolParam(description = "Source currency code, for example: CNY, USD, EUR, GBP, JPY, HKD, KRW")
            String from,
            @McpToolParam(description = "Target currency code, for example: CNY, USD, EUR, GBP, JPY, HKD, KRW")
            String to,
            @McpToolParam(required = false, description = "Amount to convert. Defaults to 1.")
            BigDecimal amount
    ) {
        log.info("Query exchange rate: {} -> {}, amount={}", from, to, amount);
        if (from == null || from.isBlank() || to == null || to.isBlank()) {
            return error("Source and target currency codes are required.");
        }

        String fromUpper = from.trim().toUpperCase();
        String toUpper = to.trim().toUpperCase();
        BigDecimal queryAmount = amount != null ? amount : BigDecimal.ONE;
        if (queryAmount.signum() < 0) {
            return error("Amount must be zero or positive.");
        }

        if (!EXCHANGE_RATES.containsKey(fromUpper)) {
            return error("Unsupported source currency: " + from + ". " + supportedCurrencies());
        }

        if (!EXCHANGE_RATES.containsKey(toUpper)) {
            return error("Unsupported target currency: " + to + ". " + supportedCurrencies());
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

    private static Response error(String message) {
        return new Response("error", message, null, null, null, null);
    }

    private static String supportedCurrencies() {
        return "Supported codes: CNY, USD, EUR, GBP, JPY, HKD, KRW.";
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
