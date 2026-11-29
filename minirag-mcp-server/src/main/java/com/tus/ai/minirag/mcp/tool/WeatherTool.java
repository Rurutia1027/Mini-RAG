package com.tus.ai.minirag.mcp.tool;


import lombok.extern.slf4j.Slf4j;
import org.springaicommunity.mcp.annotation.McpTool;
import org.springaicommunity.mcp.annotation.McpToolParam;
import org.springframework.stereotype.Component;

import java.time.LocalDate;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

@Slf4j
@Component
public class WeatherTool {

    private static final Random RANDOM = new Random();
    private static final String[] WEATHER_CONDITIONS = {
            "Sunny", "Cloudy", "Overcast", "Light rain", "Moderate rain", "Heavy rain"
    };
    private static final DateTimeFormatter DATE_FORMATTER = DateTimeFormatter.ofPattern("yyyy-MM-dd");

    @McpTool(
            name = "queryWeatherForecast",
            description = "Query the weather forecast for a city. Supports 1 to 7 days."
    )
    public Response queryWeatherForecast(
            @McpToolParam(description = "City name, for example: Beijing, Shanghai, Shenzhen")
            String location,
            @McpToolParam(required = false, description = "Number of days to query, from 1 to 7. Defaults to 1.")
            Integer days
    ) {
        log.info("Query the {}-day weather forecast for {}", days, location);
        int queryDays = days != null ? days : 1;

        if (queryDays < 1 || queryDays > 7) {
            return new Response("error", "The number of days must be between 1 and 7.", null);
        }

        List<DailyWeather> forecast = new ArrayList<>();
        LocalDate today = LocalDate.now();

        for (int i = 0; i < queryDays; i++) {
            LocalDate date = today.plusDays(i);
            String dateStr = date.format(DATE_FORMATTER);
            String condition = WEATHER_CONDITIONS[RANDOM.nextInt(WEATHER_CONDITIONS.length)];
            int tempHigh = 15 + RANDOM.nextInt(20);
            int tempLow = tempHigh - 5 - RANDOM.nextInt(8);

            forecast.add(new DailyWeather(dateStr, condition, tempLow, tempHigh));
        }

        String summary = String.format("Generated a %d-day weather forecast for %s.", queryDays, location);
        return new Response("success", summary, forecast);
    }

    public record DailyWeather(
            String date,
            String condition,
            int tempLow,
            int tempHigh
    ) {
    }

    public record Response(
            String status,
            String message,
            List<DailyWeather> forecast
    ) {
    }
}
