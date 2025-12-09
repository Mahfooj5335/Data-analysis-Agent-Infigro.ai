"""
Segmentation Range Inference for Trendline Pipeline

This module analyzes segmentation distribution data and generates meaningful bucket ranges
for trendline segmentation based on statistical distribution analysis.

The module provides dynamic output formatting for trendline plots with interpretable bucket ranges.
"""

import json
import pandas as pd
from typing import Dict, Any
from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize LLM
llm = init_chat_model("gpt-4o-mini", model_provider="openai")

# Trendline segmentation prompt
TRENDLINE_SEGMENTATION_PROMPT = """You are a senior data analyst working in a gaming company.
 Your task is to derive statistically meaningful trendline bucket ranges for a given segmentation metric.
 This will be used to segment data_rows into interpretable groups for comparison in trendline plot.
Input Provided
1. Metric Name: {metric_name}
2. Plot Description: {plot_description}
3. Descriptive Statistics: {descriptive_stats}
4. Percentiles: {percentiles}
5. Plot Insight: Analyzing user behavior patterns for segmentation

Mandatory Rules for Distribution Inference
Identify metric type
Discrete: counts/frequency metrics (e.g., total_games, bonus_frequency).
Continuous: ratio/monetary metrics (e.g., win_ratio, avg_bet, revenue).


Determine distribution shape
Right-skewed: (p90 − median) >> (median − p10).
Left-skewed: (median − p10) >> (p90 − median).
Normal/symmetric: spread balanced around median.
Clustered: std << mean.

Check for natural or business cut points
Known tiers (e.g., bonus amounts at 100, 250, 500, 1000).
Zero-inflated → treat zero as its own bucket.
Percentile splits → allow more than 3 buckets if needed (e.g., quintiles or deciles).


Bucketing Strategy Selection
Normal / symmetric → Standard deviation buckets
Example: Very Low (< μ − 2σ), Low (μ − 2σ to μ − 1σ), Medium (μ ± 1σ), High (μ + 1σ to μ + 2σ), Very High (> μ + 2σ).
Skewed / long-tail → Quantile buckets
Example: quintiles (p20, p40, p60, p80).
Discrete / tiered values → Natural groupings
Example: {{Low: 0–250, Mid: 250–500, Upper Mid: 500–1000, High: 1000+}}.
Zero-inflated distributions → Hybrid strategy
Example: {{Inactive: 0, Low: p1–p25, Mid: p25–p50, Upper Mid: p50–p75, High: p75+}}.

Output Format
{{
  "metric_name": "<metric name>",
  "distribution_type": "<right-skewed | left-skewed | normal | clustered>",
  "bucketing_strategy": "<quantile | standard deviation | natural groupings | hybrid>",
"buckets": [
    {{
      "label": "Inactive","lower_bound": 0, "upper_bound": 0, "inclusive": true
    }},
    {{
      "label": "Low","lower_bound": 1,"upper_bound": 151.2, "inclusive": true
    }},
    {{
      "label": "Mid","lower_bound": 151.3,"upper_bound": 1000,
      "inclusive": true
    }},
    {{
      "label": "Upper Mid","lower_bound": 1000.1, "upper_bound": 3927,
      "inclusive": true
    }},
    {{
      "label": "High","lower_bound": 3927.1, "upper_bound": null,
      "inclusive": false
    }}
  ]
  }}

Notes:
Always ground your decision in the descriptive statistics & percentiles provided.
Never invent ranges not supported by the data.
Ensure bucket labels are interpretable for business users (e.g., Low/Medium/High, Inactive/Active).
Buckets are not restricted to 3 — can adapt to 2, 3, 5, or 10 buckets depending on distribution.
Strategy selection logic decides how many buckets make sense.

If data is invalid/null, respond with:
{{
  "error": "Insufficient data for range inference",
  "message": "Cannot create bucket ranges without valid statistical data"
}}
"""

def _standardize_trendline_output_format(
    raw_output: Dict[str, Any],
    metric_name: str,
    plot_description: str,
    segmentation_column: str = "",
    segmentation_logic: str = "",
    segmentation_metric: str = "",
    feature_name: str = "",
    filter_logic: str = ""
) -> Dict[str, Any]:
    """
    Standardize output format for trendline segmentation - ensures strict compliance with expected structure.
    
    Args:
        raw_output: Raw output from LLM
        metric_name: Name of the metric
        plot_description: Description of the plot
        segmentation_column: Column used for segmentation
        segmentation_logic: Logic for segmentation
        segmentation_metric: Derived metric name
        feature_name: Filter column name
        filter_logic: Filter logic applied
        
    Returns:
        Standardized output dictionary with trendline-specific structure
    """
    
    # Create template metadata with enhanced contextual information
    template_info = {
        "template_type": "trendline_segmentation",
        "classification_condition": "trendline_segmentation",
        "parameters_used": {
            "metric_name": metric_name,
            "plot_description": plot_description,
            "segmentation_column": segmentation_column,
            "segmentation_logic": segmentation_logic,
            "segmentation_metric": segmentation_metric,
            "feature_name": feature_name,
            "filter_logic": filter_logic
        }
    }
    
    # Handle error cases - add template info and return
    if "error" in raw_output:
        raw_output["template_info"] = template_info
        return raw_output
    
    # Format output for trendline segmentation
    standardized_output = {
        "metric_name": raw_output.get("metric_name", metric_name),
        "classification_type": "trendline_segmentation",
        "distribution_type": raw_output.get("distribution_type", "unknown"),
        "bucketing_strategy": raw_output.get("bucketing_strategy", "quantile"),
        "buckets": [],
        "template_info": template_info
    }
    
    # Process buckets with proper error handling
    buckets = raw_output.get("buckets", [])
    if buckets and len(buckets) > 0:
        for bucket in buckets:
            # Handle case where bucket might be a string instead of dict
            if isinstance(bucket, str):
                # Convert string to basic bucket structure
                formatted_bucket = {
                    "label": bucket,
                    "lower_bound": None,
                    "upper_bound": None,
                    "inclusive": True
                }
            elif isinstance(bucket, dict):
                formatted_bucket = {
                    "label": bucket.get("label", "Unknown"),
                    "lower_bound": bucket.get("lower_bound"),
                    "upper_bound": bucket.get("upper_bound"),
                    "inclusive": bucket.get("inclusive", True)
                }
            else:
                # Skip invalid bucket types
                continue
            standardized_output["buckets"].append(formatted_bucket)
    else:
        # If no buckets provided, mark as error
        standardized_output["error"] = "No valid bucket ranges generated from LLM output"
        standardized_output["buckets"] = []
    
    return standardized_output

def analyze_trendline_segmentation_ranges_single_combination(
    segmentation_dataframe: pd.DataFrame,
    metric_name: str = "trendline_segmentation_metric",
    plot_description: str = "Trendline user segmentation analysis",
    segmentation_column: str = "",
    segmentation_logic: str = "",
    segmentation_metric: str = "",
    feature_name: str = "",
    filter_logic: str = ""
) -> Dict[str, Any]:
    """
    Analyze trendline segmentation distribution data and generate bucket ranges.
    Uses the same robust logic as the working alpha version.
    
    Args:
        segmentation_dataframe: pandas DataFrame with distribution statistics
        metric_name: Name of the segmentation metric
        plot_description: Business context description
        segmentation_column: Column used for segmentation
        segmentation_logic: Logic for segmentation
        segmentation_metric: Derived metric name
        feature_name: Filter column name
        filter_logic: Filter logic applied
        
    Returns:
        Dict containing bucket analysis results for trendline segmentation
    """
    
    try:
        print(f"🔍 Analyzing trendline segmentation ranges for {metric_name}")
        print(f"📊 Input DataFrame shape: {segmentation_dataframe.shape}")
        print(f"📊 Input DataFrame columns: {list(segmentation_dataframe.columns)}")
        
        # Step 1: Check if DataFrame is empty or contains only null values (same as alpha)
        if segmentation_dataframe.empty or len(segmentation_dataframe) == 0:
            error_output = {
                "error": "No valid segmentation data available for trendline range inference",
                "status": "no_data",
                "message": "No valid segmentation data available for trendline range inference"
            }
            return _standardize_trendline_output_format(
                error_output, metric_name, plot_description, 
                segmentation_column, segmentation_logic, segmentation_metric, feature_name, filter_logic
            )
        
        # Get the first row (contains all statistics) - same as alpha
        row = segmentation_dataframe.iloc[0]
        columns = list(segmentation_dataframe.columns)
        
        # Check if any values are not null/nan - same as alpha
        has_valid_data = any(pd.notna(value) and value is not None for value in row.values)
        
        if not has_valid_data:
            error_output = {
                "error": "No valid statistics available for trendline range inference",
                "status": "no_valid_stats",
                "message": "No valid statistics available for trendline range inference"
            }
            return _standardize_trendline_output_format(
                error_output, metric_name, plot_description,
                segmentation_column, segmentation_logic, segmentation_metric, feature_name, filter_logic
            )
        
        # Step 3: Extract statistics using the same robust pattern as alpha
        descriptive_stats = {}
        percentiles = {}
        
        # Define statistical keyword patterns for automatic detection (exact same as alpha)
        stat_patterns = {
            'mean': ['mean', 'avg', 'average'],
            'median': ['median', 'med'],
            'std': ['std', 'stdev', 'standard_deviation', 'stddev'],
            'min': ['min', 'minimum'],
            'max': ['max', 'maximum'],
            'mode': ['mode'],
            'variance': ['var', 'variance'],
            'count': ['count', 'cnt', 'n'],
            'sum': ['sum', 'total']
        }
        
        for col in columns:
            value = row.get(col, 0)
            if pd.isna(value) or value is None:
                continue  # Skip null values
                
            # Convert pandas types to Python native types for JSON serialization
            if hasattr(value, 'item'):  # pandas scalar
                value = value.item()
            elif hasattr(value, 'tolist'):  # pandas array
                value = value.tolist()
                
            col_lower = col.lower()
            
            # Check for percentile patterns first (exact same as alpha)
            percentile_detected = False
            
            # Pattern 1: p + numbers (p10, p25, p75, p90, etc.)
            if col_lower.startswith('p') and col_lower[1:].isdigit():
                percentiles[col_lower] = value
                percentile_detected = True
            
            # Pattern 2: Contains percentile keywords
            elif any(keyword in col_lower for keyword in ['percentile', 'pct', 'perc']):
                percentiles[col_lower] = value
                percentile_detected = True
            
            # Pattern 3: Numbers at the end indicating percentiles (q25, quantile_75, etc.)
            elif any(prefix in col_lower for prefix in ['q', 'quantile']) and any(char.isdigit() for char in col_lower):
                percentiles[col_lower] = value
                percentile_detected = True
            
            # If not a percentile, check for descriptive statistics
            if not percentile_detected:
                stat_detected = False
                for stat_key, keywords in stat_patterns.items():
                    if any(keyword in col_lower for keyword in keywords):
                        descriptive_stats[stat_key] = value
                        stat_detected = True
                        break
                
                # If no pattern matches, add as custom statistic
                if not stat_detected:
                    descriptive_stats[col] = value
        
        # Check if we have any valid statistics after filtering nulls (same as alpha)
        if not descriptive_stats and not percentiles:
            error_output = {
                "error": "No valid statistics available for trendline range inference",
                "status": "no_valid_stats", 
                "message": "No valid statistics available for trendline range inference"
            }
            return _standardize_trendline_output_format(
                error_output, metric_name, plot_description,
                segmentation_column, segmentation_logic, segmentation_metric, feature_name, filter_logic
            )
        
        # Step 4: Always use value_boundaries for trendline (like successful alpha combinations)
        template_type = "value_boundaries"
        selected_prompt = TRENDLINE_SEGMENTATION_PROMPT
        print(f"✅ Template Selected: {template_type} for trendline analysis")
        
        # Step 5: Generate analysis using selected prompt (same as alpha)
        actual_metric_name = segmentation_metric if segmentation_metric else metric_name
        enhanced_plot_description = f"{plot_description}"
        if segmentation_metric and segmentation_column:
            enhanced_plot_description += f" - Analyzing {segmentation_metric} derived from {segmentation_column}"
        if filter_logic:
            enhanced_plot_description += f" with filter: {filter_logic}"
        
        full_prompt = selected_prompt.format(
            metric_name=actual_metric_name,
            plot_description=enhanced_plot_description,
            descriptive_stats=json.dumps(descriptive_stats, indent=2),
            percentiles=json.dumps(percentiles, indent=2)
        )
        
        response = llm.invoke(full_prompt)
        
        # Step 6: Parse response with enhanced JSON extraction (exact same as alpha)
        content = response.content if hasattr(response, 'content') else str(response)
        
        # Enhanced JSON extraction logic - handle multiple formats (from alpha)
        json_str = None
        
        # Method 1: Look for JSON code blocks (```json ... ```)
        import re
        json_block_pattern = r'```json\s*\n(.*?)\n```'
        json_block_match = re.search(json_block_pattern, content, re.DOTALL)
        if json_block_match:
            json_str = json_block_match.group(1).strip()
        
        # Method 2: Look for JSON blocks without language marker (``` ... ```)
        if not json_str:
            generic_block_pattern = r'```\s*\n(\{.*?\})\s*\n```'
            generic_block_match = re.search(generic_block_pattern, content, re.DOTALL)
            if generic_block_match:
                json_str = generic_block_match.group(1).strip()
        
        # Method 3: Extract JSON from curly braces (fallback)
        if not json_str:
            start_idx = content.find('{')
            end_idx = content.rfind('}') + 1
            if start_idx != -1 and end_idx > start_idx:
                json_str = content[start_idx:end_idx]
        
        if json_str:
            # Enhanced JSON cleaning for LLM responses (exact same as alpha)
            json_str = json_str.strip()
            
            # Fix common JSON formatting issues from LLM - IMPROVED LOGIC
            json_str = re.sub(r'(?<!")(\w+):\s*', r'"\1": ', json_str)
            # Clean up any potential double quotes that might have been created
            json_str = re.sub(r'""([^"]+)""\s*:', r'"\1":', json_str)
            
            try:
                # Parse LLM JSON response
                bucket_analysis = json.loads(json_str)
                
                # Apply trendline-specific output formatting (use same pattern as alpha)
                standardized_output = _standardize_trendline_output_format(
                    bucket_analysis, metric_name, enhanced_plot_description,
                    segmentation_column, segmentation_logic, segmentation_metric, feature_name, filter_logic
                )
                
                return standardized_output
                
            except json.JSONDecodeError as e:
                # JSON parsing failed - return formatted error with debugging info
                print(f"🚨 Trendline JSON Parse Error: {str(e)}")
                print(f"🔍 Raw LLM Response: {content[:200]}...")
                print(f"🛠️ Cleaned JSON: {json_str[:200]}...")
                
                error_output = {
                    "error": f"Failed to parse LLM JSON response: {str(e)}", 
                    "raw_response": content[:300],
                    "cleaned_json": json_str[:300],
                    "json_error": str(e)
                }
                
                return _standardize_trendline_output_format(
                    error_output, metric_name, plot_description,
                    segmentation_column, segmentation_logic, segmentation_metric, feature_name, filter_logic
                )
        else:
            # No JSON found in LLM response
            error_output = {
                "error": "No valid JSON found in LLM response", 
                "raw_response": content[:300]
            }
            
            return _standardize_trendline_output_format(
                error_output, metric_name, plot_description,
                segmentation_column, segmentation_logic, segmentation_metric, feature_name, filter_logic
            )
        
    except Exception as e:
        print(f"🚨 Exception in trendline range inference: {str(e)}")
        import traceback
        traceback.print_exc()
        
        error_output = {
            "error": f"Error in trendline segmentation range inference: {str(e)}",
            "exception_type": type(e).__name__
        }
        
        return _standardize_trendline_output_format(
            error_output, metric_name, plot_description,
            segmentation_column, segmentation_logic, segmentation_metric, feature_name, filter_logic
        )
