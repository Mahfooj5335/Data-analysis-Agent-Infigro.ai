"""
Segmentation Range Inference

This module analyzes segmentation distribution data and generates meaningful bucket ranges
for histogram segmentation based on plot classification (value_boundaries or binary_value).

The module provides dynamic output formatting based on template selection:
- binary_value: Returns binary segments with cutoff values
- value_boundaries: Returns multiple buckets with distribution analysis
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

# Dynamic prompts based on plot classification
SEGMENTATION_PROMPTS = {
    "value_boundaries": """You are a senior data analyst working in a gaming company.
Your task is to derive statistically meaningful histogram bucket ranges for a given segmentation metric.
This will be used to segment data_rows into interpretable groups for comparison.

Input Provided:
1. Metric Name: {metric_name}
2. Plot Description: {plot_description}
3. Descriptive Statistics: {descriptive_stats}
4. Percentiles: {percentiles}
5. Plot Insight: Analyzing user behavior patterns for segmentation

CRITICAL INSTRUCTION: Only generate bucket ranges if you have valid, non-null statistical data. If the descriptive statistics or percentiles contain only null/empty values, respond with an error message instead of creating arbitrary ranges.

IMPORTANT: Respond ONLY with a valid JSON object. Do not include any explanatory text, markdown formatting, or additional commentary. Start your response immediately with the opening curly brace of the JSON.

Mandatory Rules for Distribution Inference
1. Verify data validity: Ensure mean, median, std, min, max, and percentiles are non-null numbers
2. Identify metric type
   - Discrete: counts/frequency metrics (e.g., total_games, bonus_frequency).
   - Continuous: ratio/monetary metrics (e.g., win_ratio, avg_bet, revenue).

3. Determine distribution shape (only if valid data exists)
   - Right-skewed: (p90 − median) >> (median − p10).
   - Left-skewed: (median − p10) >> (p90 − median).
   - Normal/symmetric: spread balanced around median.
   - Clustered: std << mean.

4. Check for natural or business cut points
   - Known tiers (e.g., bonus amounts at 100, 250, 500, 1000).
   - Zero-inflated → treat zero as its own bucket.
   - Percentile splits → allow more than 3 buckets if needed (e.g., quintiles or deciles).

Bucketing Strategy Selection
Normal / symmetric → Standard deviation buckets
Example: Very Low (< μ − 2σ), Low (μ − 2σ to μ − 1σ), Medium (μ ± 1σ), High (μ + 1σ to μ + 2σ), Very High (> μ + 2σ).
Skewed / long-tail → Quantile buckets
Example: quintiles (p20, p40, p60, p80).
Discrete / tiered values → Natural groupings
Example: Low: 0–250, Mid: 250–500, Upper Mid: 500–1000, High: 1000+.
Zero-inflated distributions → Hybrid strategy
Example: Inactive: 0, Low: p1–p25, Mid: p25–p50, Upper Mid: p50–p75, High: p75+.

Output Format (only with valid data) - RETURN ONLY THIS JSON STRUCTURE:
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
  ]}}


Notes:
Always ground your decision in the descriptive statistics & percentiles provided.
Never invent ranges not supported by the data.
Ensure bucket labels are interpretable for business users (e.g., Low/Medium/High, Inactive/Active).
Buckets are not restricted to 3 — can adapt to 2, 3, 5, or 10 buckets depending on distribution.
Strategy selection logic decides how many buckets make sense.


""",

    "binary_value": """You are a senior data analyst working in a gaming company.
Your task is to derive binary segmentation ranges for a given metric.
This will be used to classify data_rows into two segments for comparison and trend plots.

Input Provided:
1. Metric Name: {metric_name}
2. Plot Description: {plot_description}
3. Descriptive Statistics: {descriptive_stats}
4. Percentiles: {percentiles}
5. Plot Insight: Analyzing user behavior patterns for segmentation

CRITICAL INSTRUCTION: Only generate bucket ranges if you have valid, non-null statistical data. If the descriptive statistics or percentiles contain only null/empty values, respond with an error message instead of creating arbitrary ranges.

Mandatory Rules
1. Verify data validity: Ensure statistics like mean, median, min, max are non-null numbers
2. Always output exactly two segments (only if data is valid).
3. Dynamically infer the cutoff value from the distribution:
   - Use value 0 as the default cutoff.
   - If the distribution or context suggests otherwise (e.g., highly skewed, std-based thresholds, or business logic), adjust accordingly.
4. Output bucket ranges in a clear lower vs upper split:
   - "Low" = values <= cutoff
   - "High" = values > cutoff

If business context provides explicit labels (e.g., "Casual" vs "High Roller", "Low Deposit" vs "High Deposit"), use those instead of "Low" / "High".

Output Format (only with valid data) - RETURN ONLY THIS JSON STRUCTURE:
{{
  "metric_name": "<metric name>",
  "bucketing_strategy": "binary_cutoff",
  "cutoff_value": <numeric cutoff>,
  "buckets": [
    {{
      "label": "Low", 
      "lower_bound": null, 
      "upper_bound": <numeric cutoff>,
      "inclusive_upper": false 
    }},
    {{
      "label": "High",
      "lower_bound": <numeric cutoff>, 
      "upper_bound": null,
      "inclusive_lower": true
    }}
  ]
}}

Validation checks before returning:
lower_bound of High must equal cutoff_value (numeric).
upper_bound of Low must equal cutoff_value (numeric).
At least one of the lower_bound/upper_bound in each bucket must be null or finite within [min, max].
cutoff_value must be within [min, max] (unless domain-rule says otherwise — set cutoff_basis = "domain_rule" in that case).



If data is invalid/null, respond with:
{{
  "error": "Insufficient data for range inference",
  "message": "Cannot create bucket ranges without valid statistical data"
}}

REMEMBER: Reply with ONLY the JSON object. No explanations, no markdown, no additional text.

"""
}

def _standardize_output_format(
    raw_output: Dict[str, Any],
    template_type: str,
    behavior_analyzed: str,
    metric_name: str,
    plot_description: str,
    classification_condition: str,
    x_metric: str = "",
    x_input_feature: str = "",
    x_agg_logic: str = "",
    filter_column: str = "",
    filter_logic: str = ""
) -> Dict[str, Any]:
    """
    Standardize output format based on template type - ensures strict compliance with expected structure.
    
    Args:
        raw_output: Raw output from LLM
        template_type: 'binary_value' or 'value_boundaries'
        behavior_analyzed: Behavior analysis type
        metric_name: Name of the metric
        plot_description: Description of the plot
        classification_condition: Classification condition string
        x_metric: Actual segmentation metric name
        x_input_feature: Input feature for segmentation
        x_agg_logic: Aggregation logic
        filter_column: Filter column used
        filter_logic: Filter logic applied
        
    Returns:
        Standardized output dictionary with template-specific structure
    """
    
    # Create template metadata with enhanced contextual information
    template_info = {
        "template_type": template_type,
        "classification_condition": classification_condition,
        "parameters_used": {
            "behavior_analyzed": behavior_analyzed,
            "metric_name": metric_name,
            "plot_description": plot_description,
            "x_metric": x_metric,
            "x_input_feature": x_input_feature,
            "x_agg_logic": x_agg_logic,
            "filter_column": filter_column,
            "filter_logic": filter_logic
        }
    }
    
    # Handle error cases - add template info and return
    if "error" in raw_output:
        raw_output["template_info"] = template_info
        return raw_output
    
    # Apply template-specific formatting
    if template_type == "binary_value":
        return _format_binary_output(raw_output, template_info)
    elif template_type == "value_boundaries":
        return _format_value_boundaries_output(raw_output, template_info)
    else:
        # Invalid template type
        error_output = {
            "error": f"Invalid template_type: {template_type}",
            "template_info": template_info
        }
        return error_output

def _format_binary_output(raw_output: Dict[str, Any], template_info: Dict[str, Any]) -> Dict[str, Any]:
    """Format output for binary classification - strict binary structure."""
    
    # Extract binary segments from LLM output
    buckets = raw_output.get("buckets", [])
    cutoff_value = raw_output.get("cutoff_value", 0)
    
    # Build standardized binary output structure
    binary_output = {
        "metric_name": raw_output.get("metric_name", "binary_metric"),
        "classification_type": "binary_value",
        "bucketing_strategy": "binary_cutoff",
        "cutoff_value": cutoff_value,
        "buckets": [],
        "template_info": template_info
    }
    
    # Process binary segments (should be exactly 2)
    if buckets and len(buckets) == 2:
        for buckets in buckets:
            segment = {
                "label": buckets.get("label", "Unknown"),
                "lower_bound": buckets.get("lower_bound"),
                "upper_bound": buckets.get("upper_bound"),
                "inclusive_upper": buckets.get("inclusive_upper", False),
                "inclusive_lower": buckets.get("inclusive_lower", True)
            }
            binary_output["buckets"].append(segment)
    else:
        # Create default Low/High segments if LLM didn't provide proper binary format
        binary_output["buckets"] = [
            {
                "label": "Low",
                "lower_bound": None,
                "upper_bound": cutoff_value,
                "inclusive_upper": False
            },
            {
                "label": "High", 
                "lower_bound": cutoff_value,
                "upper_bound": None,
                "inclusive_lower": True
            }
        ]
    
    return binary_output

def _format_value_boundaries_output(raw_output: Dict[str, Any], template_info: Dict[str, Any]) -> Dict[str, Any]:
    """Format output for value boundaries classification - strict multi-bucket structure."""
    
    # Extract buckets from LLM output
    buckets = raw_output.get("buckets", [])
    
    # Build standardized value boundaries output structure
    value_boundaries_output = {
        "metric_name": raw_output.get("metric_name", "segmentation_metric"),
        "classification_type": "value_boundaries",
        "distribution_type": raw_output.get("distribution_type", "unknown"),
        "bucketing_strategy": raw_output.get("bucketing_strategy", "quantile"),
        "buckets": [],
        "template_info": template_info
    }
    
    # Process buckets (should be multiple buckets)
    if buckets and len(buckets) > 0:
        for bucket in buckets:
            formatted_bucket = {
                "label": bucket.get("label", "Unknown"),
                "lower_bound": bucket.get("lower_bound"),
                "upper_bound": bucket.get("upper_bound"),
                "inclusive": bucket.get("inclusive", True)
            }
            value_boundaries_output["buckets"].append(formatted_bucket)
    else:
        # If no buckets provided, mark as error
        value_boundaries_output["error"] = "No valid bucket ranges generated from LLM output"
        value_boundaries_output["buckets"] = []
    
    return value_boundaries_output

def analyze_segmentation_ranges_single_combination(
    segmentation_dataframe: pd.DataFrame,
    behavior_analyzed: str,
    plot_type: str = "value_boundaries",
    metric_name: str = "segmentation_metric",
    plot_description: str = "User segmentation analysis",
    x_metric: str = "",
    x_input_feature: str = "",
    x_agg_logic: str = "",
    filter_column: str = "",
    filter_logic: str = ""
) -> Dict[str, Any]:
    """
    Analyze segmentation distribution data and generate bucket ranges (OPTIMIZED for parallel processing).
    
    Args:
        segmentation_dataframe: pandas DataFrame with distribution statistics (single combination)
        behavior_analyzed: Behavior type string ('overall', 'state_based', etc.)
        plot_type: Plot type string ('binary_value', 'value_boundaries') - REQUIRED for correct template selection
        metric_name: Name of the segmentation metric
        plot_description: Business context description
        x_metric: Actual segmentation metric name (e.g., 'bonus_engagement_status')
        x_input_feature: Input feature used for segmentation (e.g., 'total_redeem_amount')
        x_agg_logic: Aggregation logic for the segmentation metric
        filter_column: Filter column used in the analysis
        filter_logic: Filter logic applied to the data
        
    Returns:
        Dict containing bucket analysis results for this single combination
    """
    
    try:
        # Step 1: Check if DataFrame is empty or contains only null values
        if segmentation_dataframe.empty or len(segmentation_dataframe) == 0:
            error_output = {
                "error": "No valid segmentation data available for range inference",
                "status": "no_data",
                "message": "No valid segmentation data available for range inference"
            }
            return _standardize_output_format(error_output, plot_type.lower(), behavior_analyzed, metric_name, plot_description, f"{behavior_analyzed}|{plot_type.lower()}", x_metric, x_input_feature, x_agg_logic, filter_column, filter_logic)
        
        # Get the first row (contains all statistics)
        row = segmentation_dataframe.iloc[0]
        columns = list(segmentation_dataframe.columns)
        
        # Check if any values are not null/nan
        has_valid_data = any(pd.notna(value) and value is not None for value in row.values)
        
        if not has_valid_data:
            error_output = {
                "error": "No valid segmentation data available for range inference",
                "status": "no_data",
                "message": "No valid segmentation data available for range inference"
            }
            return _standardize_output_format(error_output, plot_type.lower(), behavior_analyzed, metric_name, plot_description, f"{behavior_analyzed}|{plot_type.lower()}", x_metric, x_input_feature, x_agg_logic, filter_column, filter_logic)
        
        # Step 2: Select template based on plot_type classification
        plot_type_lower = plot_type.lower()
        
        # Direct template selection based on plot classification
        if plot_type_lower == "binary_value":
            template_type = "binary_value"
            selected_prompt = SEGMENTATION_PROMPTS["binary_value"]
        elif plot_type_lower == "value_boundaries":
            template_type = "value_boundaries"
            selected_prompt = SEGMENTATION_PROMPTS["value_boundaries"]
        else:
            # Invalid plot_type - return error
            error_output = {
                "error": f"Invalid plot_type: {plot_type}. Must be 'binary_value' or 'value_boundaries'",
                "valid_types": ["binary_value", "value_boundaries"]
            }
            return _standardize_output_format(error_output, "error", behavior_analyzed, metric_name, plot_description, f"{behavior_analyzed}|unknown", x_metric, x_input_feature, x_agg_logic, filter_column, filter_logic)
        
        classification_condition = f"{behavior_analyzed}|{template_type}"
        print(f"✅ Template Selected: {template_type} | Classification: {classification_condition}")
        
        # Step 3: Extract statistics from DataFrame (optimized single format)
        descriptive_stats = {}
        percentiles = {}
        
        # Define statistical keyword patterns for automatic detection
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
            
            # Check for percentile patterns first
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
        
        # Check if we have any valid statistics after filtering nulls
        if not descriptive_stats and not percentiles:
            error_output = {
                "error": "No valid statistics available for range inference",
                "status": "no_valid_stats", 
                "message": "No valid statistics available for range inference"
            }
            return _standardize_output_format(error_output, template_type, behavior_analyzed, metric_name, plot_description, classification_condition, x_metric, x_input_feature, x_agg_logic, filter_column, filter_logic)
        
        # Step 4: Generate analysis using selected prompt with extracted statistics
        # Use actual metric name if provided, fallback to generic name
        actual_metric_name = x_metric if x_metric else metric_name
        
        # Enhanced plot description with contextual information
        enhanced_plot_description = f"{plot_description}"
        if x_metric and x_input_feature:
            enhanced_plot_description += f" - Analyzing {x_metric} derived from {x_input_feature}"
        if filter_logic:
            enhanced_plot_description += f" with filter: {filter_logic}"
        
        full_prompt = selected_prompt.format(
            metric_name=actual_metric_name,
            plot_description=enhanced_plot_description,
            descriptive_stats=json.dumps(descriptive_stats, indent=2),
            percentiles=json.dumps(percentiles, indent=2)
        )
        
        response = llm.invoke(full_prompt)
        
        # Step 5: Parse response with enhanced JSON extraction
        content = response.content if hasattr(response, 'content') else str(response)
        
        # Enhanced JSON extraction logic - handle multiple formats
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
            # Enhanced JSON cleaning for LLM responses
            json_str = json_str.strip()
            

            json_str = re.sub(r'(?<!")(\w+):\s*', r'"\1": ', json_str)
            # Clean up any potential double quotes that might have been created
            json_str = re.sub(r'""([^"]+)""\s*:', r'"\1":', json_str)
            
            try:
                # Parse LLM JSON response
                bucket_analysis = json.loads(json_str)
                
                # Apply template-specific output formatting
                standardized_output = _standardize_output_format(
                    bucket_analysis, template_type, behavior_analyzed, 
                    actual_metric_name, enhanced_plot_description, classification_condition,
                    x_metric, x_input_feature, x_agg_logic, filter_column, filter_logic
                )
                
                return standardized_output
                
            except json.JSONDecodeError as e:
                # JSON parsing failed - return formatted error with debugging info
                print(f"🚨 JSON Parse Error: {str(e)}")
                print(f"🔍 Raw LLM Response: {content[:200]}...")
                print(f"🛠️ Cleaned JSON: {json_str[:200]}...")
                
                error_output = {
                    "error": f"Failed to parse LLM JSON response: {str(e)}", 
                    "raw_response": content[:300],
                    "cleaned_json": json_str[:300],
                    "json_error": str(e)
                }
                
                return _standardize_output_format(
                    error_output, template_type, behavior_analyzed, 
                    metric_name, plot_description, classification_condition,
                    x_metric, x_input_feature, x_agg_logic, filter_column, filter_logic
                )
        else:
            # No JSON found in LLM response
            print(f"🚨 No JSON Found in Response")
            print(f"🔍 Raw LLM Response: {content[:300]}...")
            
            error_output = {
                "error": "No valid JSON found in LLM response", 
                "raw_response": content[:300]
            }
            
            return _standardize_output_format(
                error_output, template_type, behavior_analyzed, 
                metric_name, plot_description, classification_condition,
                x_metric, x_input_feature, x_agg_logic, filter_column, filter_logic
            )
            
    except Exception as e:
        # Unexpected error occurred
        error_output = {
            "error": f"Unexpected error in segmentation range analysis: {str(e)}",
            "exception_type": type(e).__name__
        }
        
        return _standardize_output_format(
            error_output, "error", behavior_analyzed, 
            metric_name, plot_description, f"{behavior_analyzed}|unknown",
            x_metric, x_input_feature, x_agg_logic, filter_column, filter_logic
        )

