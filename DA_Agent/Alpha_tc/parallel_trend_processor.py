"""
Parallel processing module for trend chains.
This module provides functions to process combinations in parallel from trend2 to trend5.
"""

import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Any, Optional
import json
import traceback
from datetime import datetime
import sys
import os
import pandas as pd

# Add current directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Import trend chain functions
from trend2 import run_trend2_chain_single_plot
from trend3 import process_single_combination
from trend4 import process_single_trend_combination
from trend5 import process_single_trendline_combination
from trend6_interpreter import calculate_trendline_insights

# trendline segmentation pipeline modules
from trend_plot_classif import classify_single_trend_plot
from Segmentation_steps_trend import select_and_execute_segmentation_prompt_trend
from Segmenatation_sql_generator_trend import generate_trendline_segmentation_sql
from Segmentation_data_retriver import get_segmentation_data_from_sql
from Segmenatation_range_inference_trend import analyze_trendline_segmentation_ranges_single_combination


def process_single_combination_trend_pipeline(
    plot_data: Dict[str, Any],
    plot_index: int,
    trend1_output: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Process a single combination through the entire trend pipeline (trend2 -> trend3 -> trend4 -> trend5).
    
    Args:
        plot_data: Single plot data from trend1 output (Trendline_plot item)
        plot_index: Index of the plot being processed
        trend1_output: Complete trend1 output for business context
        
    Returns:
        Dict containing the results of the entire pipeline for this combination
    """
    combination_id = f"TrendCombination_{plot_index}"
    result = {
        "combination_id": combination_id,
        "plot_index": plot_index,
        "status": "processing",
        "plot_classification": None,
        "segmentation_steps": None,
        "segmentation_sql": None,
        "segmentation_data": None,
        "segmentation_ranges": None,
        "segmentation_prompt_info": None,
        "segmentation_range_info": None,
        "trend2_output": None,
        "trend3_output": None,
        "trend4_output": None,
        "trend5_output": None,
        "error": None,
        "processing_time": None
    }
    
    start_time = datetime.now()
    
    try:
        print(f"🔄 Starting trendline segmentation pipeline for {combination_id}")
        
        # TRENDLINE SEGMENTATION PIPELINE 
        
        # Step 0: Trendline Plot Classification

        print(f"🔄 {combination_id}: Running Trendline Plot Classification...")
        plot_classification = classify_single_trend_plot(plot_data)
        
        if "error" in plot_classification:
            result["status"] = "error" 
            result["error"] = f"Trendline Plot Classification Error: {plot_classification.get('error', 'Unknown error')}"
            return result
            
        result["plot_classification"] = {
            "classification": plot_classification,
            "status": "success"
        }
        print(f"✅ {combination_id}: Trendline Plot Classification completed")
        
        # Step 1: Trend2 Processing
        print(f"🔄 {combination_id}: Running Trend2...")
        trend2_result = run_trend2_chain_single_plot(plot_data, plot_index)
        
        if not trend2_result or "error" in trend2_result:
            result["status"] = "error"
            result["error"] = f"Trend2 Error: {trend2_result.get('error', 'Unknown error')}"
            return result
        
        result["trend2_output"] = trend2_result
        print(f"✅ {combination_id}: Trend2 completed")
        
        # Step 2: Trend3 Processing
        print(f"🔄 {combination_id}: Running Trend3...")
        
        
        # Extract metrics for this specific plot
        plot_metrics = {}
        target_plot_prefix = f"Plot_{plot_index}_"
        
        for key, value in trend2_result.items():
            if key.startswith(target_plot_prefix):
                # Remove the plot prefix to get the metric type
                metric_type = key[len(target_plot_prefix):]
                plot_metrics[metric_type] = value
        
        # Create the plot_data structure that process_single_combination expects
        plot_data_for_trend3 = {
            "plot_number": str(plot_index),
            "metrics": plot_metrics
        }
        
        # Process this specific combination through trend3
        trend3_result = process_single_combination(plot_data_for_trend3)
        
        if trend3_result is None or (hasattr(trend3_result, 'empty') and trend3_result.empty):
            result["status"] = "error"
            result["error"] = "Trend3 Error: Empty or None DataFrame returned"
            return result
        
        result["trend3_output"] = trend3_result
        print(f"✅ {combination_id}: Trend3 completed")
        
        # TRENDLINE SEGMENTATION STEPS 

        print(f"🔄 {combination_id}: Running Trendline Segmentation Steps...")
        
        # Extract segmentation parameters from trend3 result and normalize keys
        if hasattr(trend3_result, 'iloc') and len(trend3_result) > 0:
            raw_trend3 = trend3_result.iloc[0].to_dict()
        else:
            result["status"] = "error"
            result["error"] = "Trend3 Error: No valid data for segmentation pipeline"
            return result

        # Normalize keys: lowercase and replace spaces with underscores for robust lookup
        trend3_dict = {}
        for k, v in raw_trend3.items():
            if not isinstance(k, str):
                continue
            nk = k.strip().lower().replace(' ', '_').replace('-', '_')
            trend3_dict[nk] = v

        # Extract segmentation information from normalized dict
        segmentation_column = trend3_dict.get("segmentation_input_column", trend3_dict.get("segmentation_input_column", ""))
        segmentation_logic = trend3_dict.get("segmentation_logic", "")
        segmentation_metric = trend3_dict.get("segmentation_metric", trend3_dict.get("segmentation_metric", ""))

        # Extract filter1 and filter2 values (support different key casings/formats)
        filter_1_input_column = trend3_dict.get("filter_1_input_column", trend3_dict.get("filter_1_input_column", ""))
        filter_1_metric = trend3_dict.get("filter_1_metric", trend3_dict.get("filter_1_metric", ""))
        filter_1_logic = trend3_dict.get("filter_1_logic", trend3_dict.get("filter_1_logic", ""))

        filter_2_input_column = trend3_dict.get("filter_2_input_column", "")
        filter_2_metric = trend3_dict.get("filter_2_metric", "")
        filter_2_logic = trend3_dict.get("filter_2_logic", "")

        # Also set legacy-friendly names
        feature_name = filter_1_input_column
        filter_logic = filter_1_logic

        print(f"🎯 Extracted for {combination_id} - Segmentation Column: {segmentation_column}, Logic: {segmentation_logic}")

        # Generate segmentation steps for trendline (pass explicit filter1/filter2 params)
        segmentation_steps = select_and_execute_segmentation_prompt_trend(
            segmentation_column=segmentation_column,
            segmentation_logic=segmentation_logic,
            segmentation_metric=segmentation_metric,
            feature_name=feature_name,
            filter_1_input_column=filter_1_input_column,
            filter_1_Metric=filter_1_metric,
            filter_1_Logic=filter_1_logic,
            filter_2_input_column=filter_2_input_column,
            filter_2_Metric=filter_2_metric,
            filter_2_Logic=filter_2_logic
        )
        
        if not segmentation_steps or "error" in str(segmentation_steps):
            result["status"] = "error"
            result["error"] = f"Trendline Segmentation Steps Error: {segmentation_steps}"
            return result
            
        result["segmentation_steps"] = segmentation_steps
        
        # Extract and store template information from segmentation steps
        if isinstance(segmentation_steps, dict):
            template_info = segmentation_steps.get("template_info", {})
            result["segmentation_prompt_info"] = {
                "template_type": template_info.get("template_type", "unknown"),
                "classification_condition": template_info.get("classification_condition", "unknown"),
                "parameters_used": template_info.get("parameters_used", {}),
                "component": "trendline_segmentation_steps"
            }
            print(f"📋 {combination_id}: Trendline template info captured - {template_info.get('classification_condition', 'unknown')}")
        
        print(f"✅ {combination_id}: Trendline Segmentation Steps completed")
        
        print(f"🔄 {combination_id}: Running Trendline Segmentation SQL Generation...")
        
        # Extract steps content from the dictionary format (same as alpha pipeline)
        steps_content = segmentation_steps
        if isinstance(segmentation_steps, dict) and "steps_content" in segmentation_steps:
            steps_content = segmentation_steps["steps_content"]
        
        # Use the alpha pipeline approach - call generate_trendline_segmentation_sql with steps text
        try:
            from Segmenatation_sql_generator_trend import generate_trendline_segmentation_sql
            segmentation_sql_result = generate_trendline_segmentation_sql(steps_content)
            
            # Check if the result follows alpha format (dict with status, sql_query, etc.)
            if isinstance(segmentation_sql_result, dict):
                if segmentation_sql_result.get("status") == "error" or not segmentation_sql_result.get("sql_query"):
                    result["status"] = "error"
                    result["error"] = f"Trendline Segmentation SQL Generation Error: {segmentation_sql_result.get('error_message', 'No SQL generated')}"
                    return result
                segmentation_sql = segmentation_sql_result["sql_query"]
            else:
                # Fallback for legacy string return
                segmentation_sql = segmentation_sql_result
                if not segmentation_sql:
                    result["status"] = "error"
                    result["error"] = f"Trendline Segmentation SQL Generation Error: No SQL generated"
                    return result
                    
        except ImportError:
            # Fallback to legacy function with individual parameters
            from Segmenatation_sql_generator_trend import generate_trendline_segmentation_sql_legacy
            segmentation_sql = generate_trendline_segmentation_sql_legacy(
                segmentation_column=segmentation_column,
                segmentation_logic=segmentation_logic,
                segmentation_metric=segmentation_metric,
                feature_name=feature_name,
                filter_1_input_column=trend3_dict.get('filter_1_input_column', ''),
                filter_1_Metric=trend3_dict.get('filter_1_metric', ''),
                filter_1_Logic=trend3_dict.get('filter_1_logic', ''),
                filter_2_input_column=trend3_dict.get('filter_2_input_column', ''),
                filter_2_Metric=trend3_dict.get('filter_2_metric', ''),
                filter_2_Logic=trend3_dict.get('filter_2_logic', '')
            )
            
            if not segmentation_sql:
                result["status"] = "error"
                result["error"] = f"Trendline Segmentation SQL Generation Error: No SQL generated"
                return result
            
        result["segmentation_sql"] = {"sql_query": segmentation_sql}
        print(f"✅ {combination_id}: Trendline Segmentation SQL generated")
        
        #  Trendline Segmentation Data Retrieval

        print(f"🔄 {combination_id}: Running Trendline Segmentation Data Retrieval...")
        
        segmentation_data_result = get_segmentation_data_from_sql(segmentation_sql)
        
        # Check for failed data retrieval or null data - use fallback to hardcoded ranges
        segmentation_failed = False
        if segmentation_data_result["status"] == "error" or segmentation_data_result["dataframe"].empty:
            print(f"⚠️ {combination_id}: Segmentation data retrieval failed - will use hardcoded ranges in trend4")
            segmentation_failed = True
            # Store error info but don't return - continue with hardcoded ranges
            result["segmentation_data"] = {
                "status": "error",
                "error_message": segmentation_data_result.get('error_message', 'No data returned'),
                "sql_query": segmentation_data_result.get("sql_query", segmentation_sql),
                "shape": [0, 0],
                "columns": [],
                "data": [],
                "values": []
            }
        else:
            # Extract the actual dataframe from the result
            segmentation_data = segmentation_data_result["dataframe"]
            data_shape = segmentation_data.shape
            data_columns = list(segmentation_data.columns)
            
            # Check if data contains all null values (as seen in the results)
            if hasattr(segmentation_data, 'values') and segmentation_data.values is not None:
                data_values = segmentation_data.values
                if len(data_values) > 0 and all(
                    all(val is None or (hasattr(val, '__iter__') and all(v is None for v in val)) 
                        if hasattr(val, '__iter__') else val is None 
                        for val in row) if hasattr(row, '__iter__') else row is None 
                    for row in data_values
                ):
                    print(f"⚠️ {combination_id}: Segmentation data contains all null values - will use hardcoded ranges in trend4")
                    segmentation_failed = True
                
            result["segmentation_data"] = {
                "shape": data_shape,
                "columns": data_columns,
                "data": segmentation_data.to_dict('records') if hasattr(segmentation_data, 'to_dict') else None,
                "values": segmentation_data.values.tolist() if hasattr(segmentation_data, 'values') else None,
                "sql_query": segmentation_data_result["sql_query"],
                "status": segmentation_data_result["status"]
            }
            print(f"✅ {combination_id}: Trendline Segmentation Data retrieved - shape: {data_shape}")
        
        #  Trendline Segmentation Range Inference (only if data is valid)

        segmentation_ranges = {}
        if not segmentation_failed:
            print(f"🔄 {combination_id}: Running Trendline Segmentation Range Inference...")
            
            try:
                segmentation_ranges = analyze_trendline_segmentation_ranges_single_combination(
                    segmentation_dataframe=segmentation_data,
                    metric_name=f"trendline_segmentation_metric_{plot_index}",
                    plot_description="Trendline user segmentation analysis",
                    segmentation_column=segmentation_column,
                    segmentation_logic=segmentation_logic,
                    segmentation_metric=segmentation_metric,
                    feature_name=feature_name,
                    filter_logic=filter_1_logic  # Use legacy parameter name
                )
                
                # Handle different response types from range inference
                if "error" in segmentation_ranges:
                    print(f"⚠️ {combination_id}: Segmentation range inference failed - will use hardcoded ranges in trend4")
                    segmentation_failed = True
                elif segmentation_ranges.get("status") in ["no_data", "no_valid_stats"]:
                    print(f"⚠️ {combination_id}: {segmentation_ranges.get('message', 'No valid segmentation stats')} - will use hardcoded ranges in trend4")
                    segmentation_failed = True
                else:
                    print(f"✅ {combination_id}: Trendline Segmentation Range Inference completed")
                    
            except Exception as range_error:
                print(f"⚠️ {combination_id}: Range inference failed with error: {str(range_error)} - will use hardcoded ranges in trend4")
                segmentation_failed = True
                segmentation_ranges = {
                    "error": str(range_error),
                    "status": "error"
                }
        else:
            print(f"⚠️ {combination_id}: Skipping range inference due to failed segmentation data - will use hardcoded ranges in trend4")
            
        # Set appropriate segmentation ranges result
        if segmentation_failed:
            result["segmentation_ranges"] = {
                "status": "failed",
                "message": "Using hardcoded ranges in trend4 due to segmentation pipeline failure",
                "buckets": []
            }
        else:
            result["segmentation_ranges"] = segmentation_ranges
        
        # Extract and store template information from range inference
        if not segmentation_failed and isinstance(segmentation_ranges, dict) and "template_info" in segmentation_ranges:
            template_info = segmentation_ranges["template_info"]
            result["segmentation_range_info"] = {
                "template_type": template_info.get("template_type", "unknown"),
                "classification_condition": template_info.get("classification_condition", "unknown"),
                "parameters_used": template_info.get("parameters_used", {}),
                "component": "trendline_segmentation_range_inference"
            }
            print(f"📋 {combination_id}: Trendline range template info captured - {template_info.get('classification_condition', 'unknown')}")
        else:
            result["segmentation_range_info"] = {
                "template_type": "hardcoded_fallback",
                "classification_condition": "segmentation_failed",
                "parameters_used": {},
                "component": "trendline_hardcoded_ranges"
            }
            print(f"📋 {combination_id}: Using hardcoded ranges fallback - segmentation pipeline failed")
        
        # Step 3: Trend4 Processing (WITH DYNAMIC LABEL RANGES)
        print(f"🔄 {combination_id}: Running Trend4 with dynamic label ranges...")
        
        if hasattr(trend3_result, 'iloc') and len(trend3_result) > 0:
            # Convert DataFrame first row to dictionary for trend4 (preserve original keys)
            raw_trend3_row = trend3_result.iloc[0].to_dict()

            # Ensure filter keys are available in expected snake_case names for downstream code
            trend4_plot_data = dict(raw_trend3_row)  # shallow copy

            # helper to find key case-insensitively
            def find_key(d, candidates):
                for c in candidates:
                    if c in d:
                        return d[c]
                # try case-insensitive search
                for k in d.keys():
                    kl = k.lower().replace(' ', '_')
                    for cand in candidates:
                        if kl == cand.lower().replace(' ', '_'):
                            return d[k]
                return None

            # Map possible variants to normalized keys
            f1_input = find_key(raw_trend3_row, ['Filter_1_Input_Column', 'filter_1_input_column', 'Filter 1 Input Column', 'Filter_1_InputColumn'])
            f1_metric = find_key(raw_trend3_row, ['Filter_1_Metric', 'filter_1_metric', 'Filter 1 Metric'])
            f1_logic = find_key(raw_trend3_row, ['Filter_1_Logic', 'filter_1_logic', 'Filter 1 Logic'])

            f2_input = find_key(raw_trend3_row, ['Filter_2_Input_Column', 'filter_2_input_column', 'Filter 2 Input Column'])
            f2_metric = find_key(raw_trend3_row, ['Filter_2_Metric', 'filter_2_metric', 'Filter 2 Metric'])
            f2_logic = find_key(raw_trend3_row, ['Filter_2_Logic', 'filter_2_logic', 'Filter 2 Logic'])

            if f1_input is not None:
                trend4_plot_data['filter_1_input_column'] = f1_input
            if f1_metric is not None:
                trend4_plot_data['filter_1_Metric'] = f1_metric
            if f1_logic is not None:
                trend4_plot_data['filter_1_Logic'] = f1_logic

            if f2_input is not None:
                trend4_plot_data['filter_2_input_column'] = f2_input
            if f2_metric is not None:
                trend4_plot_data['filter_2_Metric'] = f2_metric
            if f2_logic is not None:
                trend4_plot_data['filter_2_Logic'] = f2_logic

            # Get bucket ranges from trendline segmentation
            bucket_ranges = []
            if not segmentation_failed and segmentation_ranges and "buckets" in segmentation_ranges and segmentation_ranges["buckets"]:
                bucket_ranges = segmentation_ranges["buckets"]
                print(f"✅ {combination_id}: Using {len(bucket_ranges)} dynamic trendline bucket ranges")
            else:
                print(f"⚠️ {combination_id}: No valid trendline segmentation ranges available, trend4 will use default hardcoded ranges")
                # Don't pass any bucket_ranges, let trend4 use its hardcoded defaults

            trend4_result = process_single_trend_combination(
                plot_data=trend4_plot_data,  # Use trend3 DataFrame output with normalized filter keys
                plot_number=str(plot_index),
                combination_index=plot_index,
                label_ranges=bucket_ranges  # Pass dynamic label ranges from segmentation pipeline
            )
        else:
            result["status"] = "error"
            result["error"] = "Trend3 result is not a valid DataFrame"
            return result
        
        if not trend4_result or trend4_result.get("has_error", False):
            result["status"] = "error"
            result["error"] = f"Trend4 Error: {trend4_result.get('error', 'Unknown error')}"
            return result
        
        result["trend4_output"] = trend4_result["sql_plan"]
        print(f"✅ {combination_id}: Trend4 completed")
        
        # Step 4: Trend5 Processing (SQL Query Generation and Trendline Plot Creation)
        print(f"🔄 {combination_id}: Running Trend5...")
        
        # Generate combination key for trend5 using trend4 result
        combination_key = trend4_result.get("combination_key", f"Combination_{plot_index}")
        sql_steps = trend4_result["sql_plan"]
        
        # Store SQL steps for partial results
        partial_trend5_data = {
            "combination_key": combination_key,
            "sql_steps": sql_steps,
            "status": "sql_steps_generated"
        }
        
        try:
            # Process through trend5
            trend5_result = process_single_trendline_combination(combination_key, sql_steps, plot_index)
            
            if trend5_result.get("has_error"):
                result["status"] = "partial_success"
                result["error"] = f"Trend5 Error: {trend5_result.get('error', 'Unknown error')}"
                partial_trend5_data.update({
                    "status": "error",
                    "error": trend5_result.get('error', 'Unknown error'),
                    "sql_query": trend5_result.get('sql_query', ''),
                })
                result["trend5_output"] = partial_trend5_data
                return result
            
            # Merge successful trend5 result with our partial data
            if isinstance(trend5_result, dict):
                trend5_result.update(partial_trend5_data)
            result["trend5_output"] = trend5_result
            print(f"✅ {combination_id}: Trend5 completed - Plot: {trend5_result.get('plot_path', 'N/A')}")
            
        except Exception as trend5_error:
            # Even if trend5 fails, save the SQL steps
            result["status"] = "partial_success"
            result["error"] = f"Trend5 Error: {str(trend5_error)}"
            partial_trend5_data.update({
                "status": "trend5_error",
                "error": f"Trend5 processing failed: {str(trend5_error)}"
            })
            result["trend5_output"] = partial_trend5_data
            print(f"⚠️ {combination_id}: Trend5 failed but SQL steps saved - {str(trend5_error)}")
        
        # Step 5: Trend6 Processing (Insight Generation)
        print(f"🧠 {combination_id}: Running Trend6 Insight Generation...")
        
        # Check if trend5 succeeded first
        if trend5_result.get("has_error"):
            result["trend6_output"] = f"Error: Trend6 skipped - Trend5 failed: {trend5_result.get('error', 'Unknown error')}"
            print(f"⚠️ {combination_id}: Trend6 skipped - Trend5 failed")
        else:
            # Extract the required inputs for trend6
            plot_path = trend5_result.get("plot_path")
            dataframe = trend5_result.get("dataframe")
            
            # Save dataframe to CSV if available (similar to alpha5 approach)
            csv_path = None
            if dataframe is not None and hasattr(dataframe, 'empty') and not dataframe.empty:
                try:
                    # Create Trend_data directory similar to Alpha_data
                    os.makedirs("Trend_data", exist_ok=True)
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    csv_path = f"Trend_data/segment_data_{combination_key}_{timestamp}.csv"
                    
                    # Convert dataframe string to actual DataFrame if needed
                    if isinstance(dataframe, str):
                        # If dataframe is string representation, we need to parse it
                        print(f"⚠️ {combination_id}: Dataframe is string, attempting to parse...")
                        import io
                        df_data = pd.read_csv(io.StringIO(dataframe))
                    else:
                        df_data = dataframe
                    
                    # Debug: Print dataframe info
                    print(f"📊 {combination_id}: DataFrame shape: {df_data.shape}")
                    print(f"📊 {combination_id}: DataFrame columns: {df_data.columns.tolist()}")
                    print(f"📊 {combination_id}: First few rows:\n{df_data.head()}")
                    
                    df_data.to_csv(csv_path, index=False)
                    print(f"✅ {combination_id}: Data saved to {csv_path}")
                except Exception as csv_error:
                    print(f"⚠️ {combination_id}: Failed to save CSV - {str(csv_error)}")
                    csv_path = None
            elif dataframe is None:
                print(f"⚠️ {combination_id}: No dataframe available from trend5")
            else:
                print(f"⚠️ {combination_id}: Dataframe is empty or invalid")
            
            if csv_path and plot_path:
                try:
                    # Create a more descriptive plan_name that matches trend6_interpreter expectations
                    # Extract metric information from combination_key or create a meaningful name
                    if hasattr(trend5_result, 'get') and 'dataframe' in trend5_result:
                        # Try to extract metric info from the dataframe columns
                        df_data = trend5_result.get('dataframe')
                        if isinstance(df_data, str):
                            import io
                            temp_df = pd.read_csv(io.StringIO(df_data))
                        else:
                            temp_df = df_data
                        
                        # Look for metric column to create better plan name
                        metric_cols = [col for col in temp_df.columns if col not in ['segment_label', 'segment_type', 'days_since_deposit']]
                        if metric_cols:
                            plan_name = f"{metric_cols[0]} by segment_label over days_since_deposit"
                        else:
                            plan_name = combination_key
                    else:
                        plan_name = combination_key
                    
                    print(f"🔍 {combination_id}: Using plan_name: {plan_name}")
                    
                    trend6_insight = calculate_trendline_insights(
                        trend1_output=trend1_output,
                        data_path=csv_path,
                        plan_name=plan_name,
                        slope_method='gradient'
                    )
                    
                    result["trend6_output"] = trend6_insight
                    print(f"✅ {combination_id}: Trend6 insight generated")
                except Exception as trend6_error:
                    result["trend6_output"] = f"Error: Trend6 insight generation failed: {str(trend6_error)}"
                    print(f"⚠️ {combination_id}: Trend6 failed - {str(trend6_error)}")
                    print(f"📄 Trend6 error traceback: {traceback.format_exc()}")
            else:
                missing_data = []
                if not csv_path:
                    missing_data.append("csv_data")
                if not plot_path:
                    missing_data.append("plot_path")
                result["trend6_output"] = f"Error: Missing required data ({', '.join(missing_data)}) for insight generation"
                print(f"⚠️ {combination_id}: Trend6 skipped - missing {', '.join(missing_data)}")
        
        result["status"] = "success"
        print(f"✅ {combination_id}: Complete pipeline finished successfully")
        
    except Exception as e:
        result["status"] = "error"
        result["error"] = f"Pipeline Error: {str(e)}"
        print(f"❌ {combination_id}: Pipeline failed - {str(e)}")
        print(f"📄 Full traceback: {traceback.format_exc()}")
    
    finally:
        end_time = datetime.now()
        result["processing_time"] = (end_time - start_time).total_seconds()
        print(f"⏱️ {combination_id}: Processing time: {result['processing_time']:.2f} seconds")
    
    return result


def process_trend_combinations_parallel(
    trend1_output: Dict[str, Any],
    max_workers: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Process all trend combinations in parallel through the entire trend pipeline.
    
    Args:
        trend1_output: Output from trend1 chain
        max_workers: Maximum number of worker threads (default: None for auto-detection)
        
    Returns:
        List of results for each combination
    """
    # Extract combinations from trend1 output (they are in trendline_plot key for trendline analysis)
    trendline_plots = trend1_output.get("trendline_plot", [])
    total_combinations = len(trendline_plots)
    
    if total_combinations == 0:
        print("❌ No combinations found in trend1 output")
        return []

    results = []
    future_to_index = {}

    # Submit all plot combinations to the thread pool
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for i, plot_data in enumerate(trendline_plots):
            future = executor.submit(process_single_combination_trend_pipeline, plot_data, i + 1, trend1_output)
            future_to_index[future] = i + 1

        completed_count = 0

        # Process completed futures as they finish
        for future in as_completed(future_to_index):
            combination_index = future_to_index[future]

            try:
                result = future.result()

                # Normalize trend3_output rows if present so downstream storage is consistent
                if result and result.get('trend3_output') is not None:
                    trend3_output = result.get('trend3_output')
                    # Convert DataFrame-like to list of dicts
                    if hasattr(trend3_output, 'to_dict'):
                        rows = trend3_output.to_dict(orient='records')
                    elif isinstance(trend3_output, (list, tuple)):
                        rows = [dict(r) if isinstance(r, dict) else r for r in trend3_output]
                    elif isinstance(trend3_output, dict):
                        rows = [trend3_output]
                    else:
                        rows = [trend3_output]

                    normalized_rows = []
                    for row in rows:
                        r = dict(row) if isinstance(row, dict) else {"value": row}
                        behavior = r.get('Behavior_analyzed') or r.get('Behavior Type') or r.get('Behavior_Type') or r.get('behavior_type') or ''
                        seg = r.get('Type_of_x-axis_classification') or r.get('Segmentation Type') or r.get('Segmentation_Type') or r.get('segmentation_type') or ''
                        # Only add the two canonical fields
                        r['Behavior_analyzed'] = behavior
                        r['Type_of_x-axis_classification'] = seg
                        # Remove all other variant keys to avoid duplication
                        keys_to_remove = ['Behavior_Type', 'behavior_type', 'Behavior Type', 'Segmentation_Type', 
                                        'Segmentation Type', 'segmentation_type']
                        for key in keys_to_remove:
                            r.pop(key, None)
                        normalized_rows.append(r)

                    result['trend3_output'] = normalized_rows

                results.append(result)
                completed_count += 1

                if result and result.get("status") == "success":
                    print(f"✅ Trend Combination {combination_index} completed successfully ({completed_count}/{total_combinations})")
                else:
                    err = result.get('error') if isinstance(result, dict) else 'Unknown error'
                    print(f"❌ Trend Combination {combination_index} failed: {err} ({completed_count}/{total_combinations})")

            except Exception as e:
                error_result = {
                    "combination_id": f"TrendCombination_{combination_index}",
                    "plot_index": combination_index,
                    "status": "error",
                    "error": f"Future execution error: {str(e)}",
                    "processing_time": None
                }
                results.append(error_result)
                completed_count += 1
                print(f"❌ Trend Combination {combination_index} future failed: {str(e)} ({completed_count}/{total_combinations})")

    # Sort results by plot_index to maintain order
    results.sort(key=lambda x: x.get("plot_index", 0))

    # Print summary
    successful_combinations = sum(1 for r in results if r.get("status") == "success")
    failed_combinations = len(results) - successful_combinations

    print(f"\n📊 Parallel Trend Processing Summary:")
    print(f"✅ Successful: {successful_combinations}/{total_combinations}")
    print(f"❌ Failed: {failed_combinations}/{total_combinations}")

    if results:
        processing_times = [r["processing_time"] for r in results if r.get("processing_time")]
        if processing_times:
            avg_processing_time = sum(processing_times) / len(processing_times)
            print(f"⏱️ Average processing time per combination: {avg_processing_time:.2f} seconds")

    return results


def get_successful_trend_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Extract and organize successful results from parallel trend processing.
    
    Args:
        results: List of results from parallel processing
        
    Returns:
        Dict containing organized successful results
    """
    successful_results = {
        "plot_classifications": {},
        "segmentation_steps": {},
        "segmentation_sql": {},
        "segmentation_data": {},
        "segmentation_ranges": {},
        "segmentation_prompt_info": {},
        "segmentation_range_info": {},
        "trend2_combined_output": {},
        "trend3_output": {},
        "trend4_output": {},
        "trend5_results": {},
        "trend6_insights": {},
        "processing_summary": {
            "total_combinations": len(results),
            "successful_combinations": 0,
            "partial_combinations": 0,
            "failed_combinations": 0,
            "failed_combination_details": []
        }
    }
    
    for result in results:
        combination_key = f"trend_combination_{result['plot_index']}"
        
        # Collect trendline segmentation results if they exist (even from failed combinations)
        if result["plot_classification"]:
            successful_results["plot_classifications"][combination_key] = result["plot_classification"]
        
        if result["segmentation_steps"]:
            successful_results["segmentation_steps"][combination_key] = result["segmentation_steps"]
        
        if result["segmentation_sql"]:
            successful_results["segmentation_sql"][combination_key] = result["segmentation_sql"]
            
        if result["segmentation_data"]:
            successful_results["segmentation_data"][combination_key] = result["segmentation_data"]
            
        if result["segmentation_ranges"]:
            successful_results["segmentation_ranges"][combination_key] = result["segmentation_ranges"]
        
        if result["segmentation_prompt_info"]:
            successful_results["segmentation_prompt_info"][combination_key] = result["segmentation_prompt_info"]
            
        if result["segmentation_range_info"]:
            successful_results["segmentation_range_info"][combination_key] = result["segmentation_range_info"]
        
        if result["status"] == "success" or result["status"] == "partial_success":
            if result["status"] == "success":
                successful_results["processing_summary"]["successful_combinations"] += 1
            else:
                successful_results["processing_summary"]["partial_combinations"] = successful_results["processing_summary"].get("partial_combinations", 0) + 1
            
            # Add trend2 output
            if result["trend2_output"]:
                successful_results["trend2_combined_output"].update(result["trend2_output"])
            
            # Add trend3 output
            if result["trend3_output"] is not None:
                    plot_key = f"Plot_{result['plot_index']}_DataFrame" 
                    # Convert DataFrame to JSON for storage (ensure DataFrame/list conversion is safe and include classification fields)
                    if hasattr(result["trend3_output"], 'to_dict'):
                        df_json = result["trend3_output"].to_dict('records')
                    else:
                        df_json = result["trend3_output"]

                    # Ensure classification fields are present in each row (if missing)
                    safe_rows = []
                    for row in df_json:
                        if isinstance(row, dict):
                            row.setdefault('Behavior_analyzed', '')
                            row.setdefault('Type_of_x-axis_classification', '')
                        safe_rows.append(row)

                    successful_results["trend3_output"][plot_key] = safe_rows
            
            # Add trend4 output (SQL plan)
            if result["trend4_output"]:
                combination_key = f"Combination_{result['plot_index']}"
                successful_results["trend4_output"][combination_key] = result["trend4_output"]
            
            # Add trend5 output (including partial results with SQL)
            if result["trend5_output"]:
                combination_key = result["trend5_output"].get("combination_key", f"Combination_{result['plot_index']}")
                trend5_data = {
                    "sql_query": result["trend5_output"].get("sql_query"),
                    "plot_path": result["trend5_output"].get("plot_path"),
                    "dataframe": result["trend5_output"].get("dataframe"),
                    "dataframe_shape": result["trend5_output"].get("dataframe", {}).shape if hasattr(result["trend5_output"].get("dataframe", {}), 'shape') else None,
                    "sql_steps": result["trend5_output"].get("sql_steps"),  # Include SQL steps
                    "status": result["trend5_output"].get("status"),  # Include status
                    "error": result["trend5_output"].get("error")  # Include error if any
                }
                successful_results["trend5_results"][combination_key] = trend5_data
            
            # Add trend6 output (insights)
            if result.get("trend6_output"):
                combination_key = result["trend5_output"].get("combination_key", f"Combination_{result['plot_index']}") if result.get("trend5_output") else f"Combination_{result['plot_index']}"
                successful_results["trend6_insights"][combination_key] = result["trend6_output"]
        
        else:
            # Failed combination - still count it and record the error
            successful_results["processing_summary"]["failed_combinations"] += 1
            successful_results["processing_summary"]["failed_combination_details"].append({
                "combination_id": result["combination_id"],
                "error": result["error"]
            })
    
    return successful_results
