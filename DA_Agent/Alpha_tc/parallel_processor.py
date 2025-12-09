"""
Parallel processing module for alpha chains.
This module provides functions to process combinations in parallel from alpha2 to alpha5.
"""

import asyncio
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Any, Tuple, Optional
import json
import traceback
import os
from datetime import datetime
# Import alpha chain functions
from alpha2 import run_alpha2_chain_single_plot
from alpha3 import process_single_combination_alpha3
from alpha4 import run_alpha4_single_combination
from alpha5 import generate_plot_from_dataframe
from alpha6_interpreter import calculate_bar_chart_insights

# Import new segmentation chain functions
from alpha_plot_classif import classify_single_combination_alpha1
from Segmentation_steps import select_and_execute_segmentation_prompt_single_combination
from Segmentation_sql_generator import generate_segmentation_sql
from Segmentation_data_retriver import get_segmentation_data_from_sql
from Segmentation_range_inference import analyze_segmentation_ranges_single_combination


def process_single_combination_pipeline(
    plot_data: Dict[str, Any],
    plot_index: int,
    alpha1_output: Dict[str, Any],
    sql_query_gen_func: callable,
    data_retriev_func: callable

) -> Dict[str, Any]:
    """
    Process a single combination through the entire pipeline including new segmentation chains.
    
    NEW FLOW:
    1. alpha_plot_classif.py → classification for each combination
    2. Segmentation_steps.py → dynamic prompts based on classification  
    3. Segmentation_sql_generator.py → SQL generation
    4. Segmentation_data_retriver.py → data retrieval
    5. Segmentation_range_inference.py → dynamic label ranges
    6. alpha2 → alpha3 → alpha4 (with dynamic label ranges) → alpha5 → alpha6
    
    Args:
        plot_data: Single plot data from alpha1 output
        plot_index: Index of the plot being processed
        alpha1_output: Complete alpha1 output for business context
        sql_query_gen_func: Function to generate SQL queries
        data_retriev_func: Function to retrieve data from database
        
    Returns:
        Dict containing the results of the entire pipeline for this combination
    """
    combination_id = f"Combination_{plot_index}"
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
        "alpha2_output": None,
        "alpha3_output": None,
        "alpha4_output": None,
        "alpha5_output": None,
        "alpha6_insight": None,
        "error": None,
        "processing_time": None
    }
    
    start_time = datetime.now()
    
    try:
        print(f"🔄 Starting NEW segmentation pipeline for {combination_id}")
        
        #  Alpha SEGMENTATION PIPELINE 
        
        # Step 0: Plot Classification
        print(f"🔄 {combination_id}: Running Plot Classification...")
        plot_classification = classify_single_combination_alpha1(plot_data, plot_index)
        
        if plot_classification.get("status") == "error":
            result["status"] = "error" 
            result["error"] = f"Plot Classification Error: {plot_classification.get('error', 'Unknown error')}"
            return result
            
        result["plot_classification"] = plot_classification
        print(f"✅ {combination_id}: Plot Classification completed - {plot_classification.get('classification', {}).get('Behavior_analyzed', 'unknown')}")
        
        # ALPHA PIPELINE ..
        
        # Step 1: Alpha2 Processing
        print(f"🔄 {combination_id}: Running Alpha2...")
        alpha2_result = run_alpha2_chain_single_plot(plot_data, plot_index)
        
        print(f"🔍 Alpha2 result type: {type(alpha2_result)}")
        print(f"🔍 Alpha2 result keys: {list(alpha2_result.keys()) if isinstance(alpha2_result, dict) else 'Not a dict'}")
        
        if not alpha2_result or (isinstance(alpha2_result, dict) and "error" in alpha2_result):
            result["status"] = "error"
            result["error"] = f"Alpha2 Error: {alpha2_result.get('error', 'No output from Alpha2') if isinstance(alpha2_result, dict) else 'Alpha2 returned invalid result'}"
            return result
        
        result["alpha2_output"] = alpha2_result
        print(f"✅ {combination_id}: Alpha2 completed")
        
        # Step 2: Alpha3 Processing 
        print(f"🔄 {combination_id}: Running Alpha3...")
        
        # Convert Alpha2 output to serializable format
        print(f"🔍 Converting Alpha2 output to serializable format...")
        alpha2_dict = {}
        for key, mapping in alpha2_result.items():
            print(f"🔍 Processing key: {key}, type: {type(mapping)}")
            if hasattr(mapping, 'Category'):
                alpha2_dict[key] = {
                    "Category": mapping.Category,
                    "Mapped Feature": mapping.Mapped_Feature,
                    "Description": mapping.Description,
                    "Aggregation / Filtering / Extraction Logic": mapping.Aggregation_Filtering_Logic
                }
                print(f"✅ Serialized using Category attribute")
            elif isinstance(mapping, dict):
                alpha2_dict[key] = mapping
                print(f"✅ Already a dictionary")
            else:
                try:
                    alpha2_dict[key] = {
                        "Category": getattr(mapping, 'Category', ''),
                        "Mapped Feature": getattr(mapping, 'Mapped_Feature', getattr(mapping, 'Mapped Feature', '')),
                        "Description": getattr(mapping, 'Description', ''),
                        "Aggregation / Filtering / Extraction Logic": getattr(mapping, 'Aggregation_Filtering_Logic', getattr(mapping, 'Aggregation / Filtering / Extraction Logic', ''))
                    }
                    print(f"✅ Serialized using getattr fallback")
                except Exception as e:
                    print(f"❌ Serialization failed: {e}")
                    alpha2_dict[key] = mapping
        
        print(f"🔍 Serialization complete. Keys in alpha2_dict: {list(alpha2_dict.keys())}")
        
        alpha3_result = process_single_combination_alpha3(alpha2_dict, plot_index)
        
        if not alpha3_result or "error" in alpha3_result:
            result["status"] = "error"
            result["error"] = f"Alpha3 Error: {alpha3_result.get('error', 'Unknown error')}"
            return result
        
        result["alpha3_output"] = alpha3_result
        print(f"✅ {combination_id}: Alpha3 completed")
        
        # SEGMENTATION PIPELINE 
        
        # Step 3: Segmentation Steps Generation
        print(f"🔄 {combination_id}: Running Segmentation Steps...")
        
        # Extract individual parameters from dictionaries 
        classification = plot_classification.get('classification', {})
        behavior_analyzed = classification.get("Behavior_analyzed", "overall")
        plot_type = classification.get("Type_of_x-axis_classification", "value_boundaries")
        
        x_axis_info = alpha3_result.get("x-axis", {})
        filter_info = alpha3_result.get("filter", {})
        
        x_metric = x_axis_info.get("segmentation_metric", "")
        x_input_feature = x_axis_info.get("input_column_name_2", "")
        x_agg_logic = x_axis_info.get("Aggregation_Logic_2", "")
        
        filter_column = filter_info.get("filter_input_column", "")
        filter_logic = filter_info.get("filter_logic", "")
        
        # Handle case where no filter is provided
        if filter_column == "no_filter" or not filter_column:
            filter_column = ""
            filter_logic = ""
        
        print(f"🎯 Extracted for {combination_id} - Behavior: {behavior_analyzed}, Plot Type: {plot_type}, X-metric: {x_metric}")
        
        # Call with individual parameters (no dictionaries!)
        segmentation_steps = select_and_execute_segmentation_prompt_single_combination(
            behavior_analyzed=behavior_analyzed,
            x_metric=x_metric,
            x_input_feature=x_input_feature,
            x_agg_logic=x_agg_logic,
            filter_column=filter_column,
            filter_logic=filter_logic,
            plot_type=plot_type
        )
        
        if not segmentation_steps or "error" in str(segmentation_steps):
            result["status"] = "error"
            result["error"] = f"Segmentation Steps Error: {segmentation_steps}"
            return result
            
        result["segmentation_steps"] = segmentation_steps
        
        # Extract and store template information from segmentation steps
        if isinstance(segmentation_steps, dict):
            template_info = segmentation_steps.get("template_info", {})
            result["segmentation_prompt_info"] = {
                "template_type": template_info.get("template_type", "unknown"),
                "classification_condition": template_info.get("classification_condition", "unknown"),
                "parameters_used": template_info.get("parameters_used", {}),
                "component": "segmentation_steps"
            }
            print(f"📋 {combination_id}: Template info captured - {template_info.get('classification_condition', 'unknown')}")
        
        print(f"✅ {combination_id}: Segmentation Steps completed")
        
        # Step 4: Segmentation SQL Generation  
        print(f"🔄 {combination_id}: Running Segmentation SQL Generation...")
        
        # Extract steps content from the dictionary format
        steps_content = segmentation_steps
        if isinstance(segmentation_steps, dict) and "steps_content" in segmentation_steps:
            steps_content = segmentation_steps["steps_content"]
        
        segmentation_sql = generate_segmentation_sql(steps_content)
        
        if segmentation_sql.get("status") == "error" or not segmentation_sql.get("sql_query"):
            result["status"] = "error"
            result["error"] = f"Segmentation SQL Generation Error: {segmentation_sql}"
            return result
            
        result["segmentation_sql"] = segmentation_sql
        print(f"✅ {combination_id}: Segmentation SQL generated")
        
        # Step 5: Segmentation Data Retrieval
        print(f"🔄 {combination_id}: Running Segmentation Data Retrieval...")
        
        # Extract SQL query from segmentation_sql result
        sql_query = segmentation_sql.get("sql_query", "")
        if not sql_query:
            result["status"] = "error"
            result["error"] = f"No SQL query found in segmentation result: {segmentation_sql}"
            return result
        
        segmentation_data = get_segmentation_data_from_sql(sql_query)
        
        if segmentation_data is None or (hasattr(segmentation_data, 'empty') and segmentation_data.empty):
            result["status"] = "error"
            result["error"] = f"Segmentation Data Retrieval Error: No data returned"
            return result
            
        # Handle different return types from data retrieval
        if hasattr(segmentation_data, 'shape'):
            # It's a DataFrame
            data_shape = segmentation_data.shape
            data_columns = list(segmentation_data.columns)
        elif isinstance(segmentation_data, dict) and 'dataframe' in segmentation_data:
            # It's a dict with dataframe
            df = segmentation_data['dataframe']
            data_shape = df.shape
            data_columns = list(df.columns)
            segmentation_data = df  # Use the actual dataframe for subsequent steps
        else:
            # Unknown format
            data_shape = "Unknown"
            data_columns = None
            
        result["segmentation_data"] = {
            "shape": data_shape,
            "columns": data_columns,
            "data": segmentation_data.to_dict('records') if hasattr(segmentation_data, 'to_dict') else None,
            "values": segmentation_data.values.tolist() if hasattr(segmentation_data, 'values') else None
        }
        print(f"✅ {combination_id}: Segmentation Data retrieved - shape: {data_shape}")
        
        # Step 6: Segmentation Range Inference (OPTIMIZED for parallel processing)
        print(f"🔄 {combination_id}: Running Segmentation Range Inference...")
        
        # Extract behavior_analyzed and plot_type from classification (individual parameters)
        classification = plot_classification.get('classification', {})
        behavior_analyzed = classification.get('Behavior_analyzed', 'overall')
        plot_type = classification.get('Type_of_x-axis_classification', 'value_boundaries')
        
        segmentation_ranges = analyze_segmentation_ranges_single_combination(
            segmentation_dataframe=segmentation_data,
            behavior_analyzed=behavior_analyzed,
            plot_type=plot_type,
            metric_name=f"segmentation_metric_{plot_index}",
            plot_description="User segmentation analysis",
            x_metric=x_metric,
            x_input_feature=x_input_feature,
            x_agg_logic=x_agg_logic,
            filter_column=filter_column,
            filter_logic=filter_logic
        )
        
        # Handle different response types from range inference
        if "error" in segmentation_ranges:
            result["status"] = "error"
            result["error"] = f"Segmentation Range Inference Error: {segmentation_ranges['error']}"
            return result
        elif segmentation_ranges.get("status") in ["no_data", "no_valid_stats"]:
            # Handle case where there's no valid data for segmentation
            result["segmentation_ranges"] = {
                "status": segmentation_ranges["status"],
                "message": segmentation_ranges["message"],
                "buckets": []
            }
            print(f"⚠️ {combination_id}: {segmentation_ranges['message']}")
        else:
            result["segmentation_ranges"] = segmentation_ranges
        
        # Extract and store template information from range inference
        if isinstance(segmentation_ranges, dict) and "template_info" in segmentation_ranges:
            template_info = segmentation_ranges["template_info"]
            if "segmentation_range_info" not in result:
                result["segmentation_range_info"] = {}
            result["segmentation_range_info"] = {
                "template_type": template_info.get("template_type", "unknown"),
                "classification_condition": template_info.get("classification_condition", "unknown"),
                "parameters_used": template_info.get("parameters_used", {}),
                "component": "segmentation_range_inference"
            }
            print(f"📋 {combination_id}: Range template info captured - {template_info.get('classification_condition', 'unknown')}")
            
        print(f"✅ {combination_id}: Segmentation Range Inference completed")
        
        print(f"🔄 {combination_id}: Running Alpha4 with dynamic label ranges...")
        
        # Extract individual parameters for alpha4 (TRUE parallel processing)
        y_axis = alpha3_result.get("y-axis", {})
        plot_id = alpha3_result.get("plot_id", f"Plot_{plot_index}")
        
        y_column = y_axis.get("Output_column_name", "")
        y_input_feature = y_axis.get("input_column_name_1", "")
        y_agg_logic = y_axis.get("Aggregation_Logic_1", "")
        
        # Get bucket ranges from segmentation
        bucket_ranges = []
        if segmentation_ranges and "buckets" in segmentation_ranges:
            bucket_ranges = segmentation_ranges["buckets"]
            print(f"✅ {combination_id}: Using {len(bucket_ranges)} dynamic bucket ranges")
        else:
            print(f"⚠️ {combination_id}: No segmentation ranges available, will use default ranges")
        
        print(f"🎯 Extracted for {combination_id} - Plot: {plot_id}, Y-column: {y_column}")
        
        # Call alpha4 with individual parameters (no dictionaries!)
        alpha4_result = run_alpha4_single_combination(
            plot_id=plot_id,
            y_column=y_column,
            y_input_feature=y_input_feature,
            y_agg_logic=y_agg_logic,
            x_metric=x_metric,
            x_input_feature=x_input_feature,
            x_agg_logic=x_agg_logic,
            filter_column=filter_column,
            filter_logic=filter_logic,
            behavior_analyzed=behavior_analyzed,
            bucket_ranges=bucket_ranges
        )
        
        if "error" in alpha4_result:
            result["status"] = "error"
            result["error"] = f"Alpha4 Error: {alpha4_result['error']}"
            return result
        
        result["alpha4_output"] = alpha4_result
        print(f"✅ {combination_id}: Alpha4 completed with dynamic label ranges")
        
        # Step 8: Alpha5 Processing (SQL Query Generation and Plot Creation)
        print(f"🔄 {combination_id}: Running Alpha5...")
        
        # Extract the plan name and SQL steps
        plan_name = list(alpha4_result.keys())[0]
        sql_steps = alpha4_result[plan_name]
        
        
        # Generate SQL query
        sql_result = sql_query_gen_func({plan_name: sql_steps})
        
        if not sql_result.query:
            result["status"] = "partial_success"
            result["error"] = "Failed to generate SQL query"
            result["alpha5_output"] = {
                "status": "error",
                "error": "Failed to generate SQL query",
                "sql_steps": sql_steps,
                "plan_name": plan_name
            }
            return result
        
        print(f"✅ {combination_id}: SQL Query generated")
        
        # Store SQL query and steps for partial results
        partial_alpha5_data = {
            "sql_query": sql_result.query,
            "sql_steps": sql_steps,
            "plan_name": plan_name,
            "status": "sql_generated"
        }
        
        try:
            # Execute SQL query to get data
            df = data_retriev_func(sql_result.query)
            
            if df.empty:
                result["status"] = "partial_success"
                result["error"] = "SQL query returned no data"
                partial_alpha5_data.update({
                    "status": "error",
                    "error": "SQL query returned no data",
                    "dataframe_shape": (0, 0)
                })
                result["alpha5_output"] = partial_alpha5_data
                return result

            print(f"✅ {combination_id}: Data retrieved, shape: {df.shape}")
            partial_alpha5_data["dataframe_shape"] = df.shape
            
            # Save dataframe as CSV for alpha6 interpreter
            os.makedirs("Alpha_data", exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_filename = f"Alpha_data/segment_data_{combination_id}_{timestamp}.csv"
            df.to_csv(csv_filename, index=False)
            partial_alpha5_data["csv_filename"] = csv_filename
            print(f"✅ {combination_id}: Data saved to {csv_filename}")
            
            # Generate plot
            plot_result = generate_plot_from_dataframe(df, plan_name, sql_result.query)
            
            if isinstance(plot_result, dict):
                plot_result.update(partial_alpha5_data)
            else:
                plot_result = partial_alpha5_data
                plot_result["plot_generation_error"] = "Invalid plot result format"
            
            result["alpha5_output"] = plot_result
            
        except Exception as plot_error:
            result["status"] = "partial_success"
            result["error"] = f"Plot generation failed: {str(plot_error)}"
            partial_alpha5_data.update({
                "status": "plot_error",
                "error": f"Plot generation failed: {str(plot_error)}"
            })
            result["alpha5_output"] = partial_alpha5_data
            print(f"⚠️ {combination_id}: Plot generation failed but SQL saved - {str(plot_error)}")
            
            # Set plot_result for alpha6 interpreter (even if plot failed)
            plot_result = partial_alpha5_data
        
        # Step 5: Alpha6 Interpreter Processing (Generate Insights)
        print(f"🔄 {combination_id}: Running Alpha6 Interpreter...")
        
        # Check if CSV data is available (regardless of plot success)
        csv_filename = partial_alpha5_data.get("csv_filename")
        if csv_filename and os.path.exists(csv_filename):
            try:
                # Extract component of insight and specific plot data
                component_of_insight = alpha1_output.get("Component of Insight", {})
                
                insight = calculate_bar_chart_insights(
                    alpha1_output=alpha1_output,
                    data_path=csv_filename,
                    plan_name=plan_name
                )
                result["alpha6_insight"] = insight
                print(f"✅ {combination_id}: Alpha6 Interpreter completed")
            except Exception as e:
                print(f"⚠️ {combination_id}: Alpha6 Interpreter failed - {str(e)}")
                result["alpha6_insight"] = f"Error generating insight: {str(e)}"
        else:
            result["alpha6_insight"] = "No insight generated - data unavailable"
            print(f"⚠️ {combination_id}: Skipping Alpha6 - no CSV data file available")
        
        print(f"✅ {combination_id}: Alpha6 Interpreter processing completed")
        
        result["status"] = "success"
        print(f"✅ {combination_id}: Complete NEW pipeline completed successfully")
        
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


def process_combinations_parallel(
    alpha1_output: Dict[str, Any],
    sql_query_gen_func: callable,
    data_retriev_func: callable,
    max_workers: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Process all combinations in parallel through the entire alpha pipeline.
    
    Args:
        alpha1_output: Output from alpha1 chain
        sql_query_gen_func: Function to generate SQL queries
        data_retriev_func: Function to retrieve data from database
        max_workers: Maximum number of worker threads (default: None for auto-detection)
        
    Returns:
        List of results for each combination
    """
    # Extract bar chart plots from alpha1 output
    bar_chart_plots = alpha1_output.get("Bar_chart_plot", [])
    total_combinations = len(bar_chart_plots)
    
    if total_combinations == 0:
        print("❌ No combinations found in alpha1 output")
        return []
    
    print(f"🚀 Starting parallel processing of {total_combinations} combinations")
    print(f"🔧 Using max_workers: {max_workers if max_workers else 'Auto-detected'}")
    
    # Use ThreadPoolExecutor for I/O bound operations (API calls, database queries)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all combinations for processing
        future_to_combination = {
            executor.submit(
                process_single_combination_pipeline,
                plot_data,
                i + 1,
                alpha1_output,
                sql_query_gen_func,
                data_retriev_func
            ): i + 1
            for i, plot_data in enumerate(bar_chart_plots)
        }
        
        results = []
        completed_count = 0
        
        # Process completed futures as they finish
        for future in as_completed(future_to_combination):
            combination_index = future_to_combination[future]
            
            try:
                result = future.result()
                results.append(result)
                completed_count += 1
                
                if result["status"] == "success":
                    print(f"✅ Combination {combination_index} completed successfully ({completed_count}/{total_combinations})")
                else:
                    print(f"❌ Combination {combination_index} failed: {result['error']} ({completed_count}/{total_combinations})")
                    
            except Exception as e:
                error_result = {
                    "combination_id": f"Combination_{combination_index}",
                    "plot_index": combination_index,
                    "status": "error",
                    "error": f"Future execution error: {str(e)}",
                    "processing_time": None
                }
                results.append(error_result)
                completed_count += 1
                print(f"❌ Combination {combination_index} future failed: {str(e)} ({completed_count}/{total_combinations})")
    
    # Sort results by plot_index to maintain order
    results.sort(key=lambda x: x["plot_index"])
    
    # Print summary
    successful_combinations = sum(1 for r in results if r["status"] == "success")
    failed_combinations = len(results) - successful_combinations
    
    print(f"\n📊 Parallel Processing Summary:")
    print(f"✅ Successful: {successful_combinations}/{total_combinations}")
    print(f"❌ Failed: {failed_combinations}/{total_combinations}")
    
    if results:
        avg_processing_time = sum(r["processing_time"] for r in results if r["processing_time"]) / len([r for r in results if r["processing_time"]])
        print(f"⏱️ Average processing time per combination: {avg_processing_time:.2f} seconds")
    
    return results


def get_successful_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Extract and organize successful results from parallel processing including new segmentation outputs.
    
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
        "alpha2_combined_output": {},
        "alpha3_output": [],
        "alpha4_output": {},
        "alpha5_results": {},
        "alpha6_insights": {},
        "processing_summary": {
            "total_combinations": len(results),
            "successful_combinations": 0,
            "partial_combinations": 0,
            "failed_combinations": 0,
            "failed_combination_details": []
        }
    }
    
    for result in results:
        combination_key = f"combination_{result['plot_index']}"
        
        # Collect partial Alpha results even from failed combinations
        # NEW: Always collect Alpha2, Alpha3 results regardless of overall status
        if result["alpha2_output"]:
            alpha2_dict = {}
            for key, mapping in result["alpha2_output"].items():
                if hasattr(mapping, 'Category'):
                    alpha2_dict[key] = {
                        "Category": mapping.Category,
                        "Mapped Feature": mapping.Mapped_Feature,
                        "Description": mapping.Description,
                        "Aggregation / Filtering / Extraction Logic": mapping.Aggregation_Filtering_Logic
                    }
                elif isinstance(mapping, dict):
                    # Normalize classification dicts
                    norm = dict(mapping)
                    behavior = mapping.get('Behavior_analyzed') or mapping.get('Behavior Type') or mapping.get('Behavior_Type') or mapping.get('behavior_type')
                    seg = mapping.get('Type_of_x-axis_classification') or mapping.get('Segmentation Type') or mapping.get('Segmentation_Type') or mapping.get('segmentation_type')
                    if behavior is not None:
                        norm.setdefault('Behavior_analyzed', behavior)
                        norm.setdefault('Behavior_Type', behavior)
                    if seg is not None:
                        norm.setdefault('Type_of_x-axis_classification', seg)
                        norm.setdefault('Segmentation_Type', seg)
                        norm.setdefault('Segmentation Type', seg)
                    alpha2_dict[key] = norm
                else:
                    try:
                        alpha2_dict[key] = {
                            "Category": getattr(mapping, 'Category', ''),
                            "Mapped Feature": getattr(mapping, 'Mapped_Feature', getattr(mapping, 'Mapped Feature', '')),
                            "Description": getattr(mapping, 'Description', ''),
                            "Aggregation / Filtering / Extraction Logic": getattr(mapping, 'Aggregation_Filtering_Logic', getattr(mapping, 'Aggregation / Filtering / Extraction Logic', ''))
                        }
                    except Exception:
                        alpha2_dict[key] = mapping
            successful_results["alpha2_combined_output"].update(alpha2_dict)
        
        if result["alpha3_output"]:
            successful_results["alpha3_output"].append(result["alpha3_output"])
        
        # Collect segmentation results if they exist (even from failed combinations)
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
        
        # Now check overall status for success/partial/failed counting
        if result["status"] == "success" or result["status"] == "partial_success":
            if result["status"] == "success":
                successful_results["processing_summary"]["successful_combinations"] += 1
            else:
                successful_results["processing_summary"]["partial_combinations"] = successful_results["processing_summary"].get("partial_combinations", 0) + 1
            
            # Collect remaining results only for successful combinations
            if result["alpha4_output"]:
                successful_results["alpha4_output"].update(result["alpha4_output"])
            
            if result["alpha5_output"]:
                plan_name = list(result["alpha4_output"].keys())[0] if result["alpha4_output"] else f"Plan_{result['plot_index']}"
                successful_results["alpha5_results"][plan_name] = result["alpha5_output"]
            
            if result["alpha6_insight"]:
                plan_name = list(result["alpha4_output"].keys())[0] if result["alpha4_output"] else f"Plan_{result['plot_index']}"
                successful_results["alpha6_insights"][plan_name] = result["alpha6_insight"]
        
        else:
            # Failed combination - still count it and record the error
            successful_results["processing_summary"]["failed_combinations"] += 1
            successful_results["processing_summary"]["failed_combination_details"].append({
                "combination_id": result["combination_id"],
                "error": result["error"]
            })
    
    return successful_results
