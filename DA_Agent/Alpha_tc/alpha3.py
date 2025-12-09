import pandas as pd
import itertools
import json


def iterate_alpha3_processing(alpha2_output: dict, specific_plot_id: str = None):
    """
    Iterator function that processes alpha2 output one combination at a time.
    Can process all combinations or a specific one for parallel processing.
    
    Args:
        alpha2_output (dict): Combined output from alpha2 processing
        specific_plot_id (str, optional): Process only this specific plot_id (e.g., "Plot_1")
        
    Yields:
        dict: Contains combination_index, combination_data, and processing status
    """
    # 1. Group metrics by plot and category
    plots = {}
    
    for key, value in alpha2_output.items():

        parts = key.split('_', 2)
        if len(parts) >= 3:
            plot_id = f"{parts[0]}_{parts[1]}" 
            metric_name = parts[2]  

            category = value.get("Category", "unknown")
            
            if plot_id not in plots:
                plots[plot_id] = {}
            plots[plot_id][category] = {
                "key": key,
                "value": value,
                "metric_name": metric_name
            }
    
    # 2. Process each plot combination individually
    combination_index = 0
    
    for plot_id, plot_data in plots.items():
        # If specific_plot_id is provided, only process that one
        if specific_plot_id and plot_id != specific_plot_id:
            continue
            
        # Check if we have all required components for this plot
        y_axis_data = None
        x_axis_data = None
        filter_data = []
        
        # Find Y-axis data
        if "y-axis" in plot_data:
            y_axis_data = plot_data["y-axis"]
        
        # Find X-axis data  
        if "x-axis" in plot_data:
            x_axis_data = plot_data["x-axis"]
            
        # Find filter data (can be filter1, filter2, etc.)
        for category_key in plot_data:
            if category_key.startswith("filter"):
                filter_data.append(plot_data[category_key])
        
        # Create combination if we have required components
        if y_axis_data and x_axis_data:
            combination_index += 1
            
            # Build Y-axis JSON
            y_json = {
                "Category": "Y-axis",
                "Output_column_name": y_axis_data["metric_name"],
                "input_column_name_1": y_axis_data["value"]["Mapped Feature"],
                "Description": y_axis_data["value"]["Description"],
                "Aggregation_Logic_1": y_axis_data["value"]["Aggregation / Filtering / Extraction Logic"]
            }
            
            # Build X-axis JSON
            x_json = {
                "Category": "X-axis",
                "segmentation_metric": x_axis_data["metric_name"],
                "input_column_name_2": x_axis_data["value"]["Mapped Feature"],
                "Description": x_axis_data["value"]["Description"],
                "Aggregation_Logic_2": x_axis_data["value"]["Aggregation / Filtering / Extraction Logic"]
            }
            
            # Build Filter JSON (handle multiple filters if present)
            if filter_data:
                for f_data in filter_data:
                    f_json = {
                        "Category": "filter",
                        "filter_input_column": f_data["value"]["Mapped Feature"],
                        "Description": f_data["value"]["Description"],
                        "filter_logic": f_data["value"]["Aggregation / Filtering / Extraction Logic"]
                    }
                    
                    combination_data = {
                        "plot_id": plot_id,
                        "y-axis": y_json,
                        "x-axis": x_json,
                        "filter": f_json
                    }
                    
                    yield {
                        "combination_index": combination_index,
                        "combination_data": combination_data,
                        "has_error": False,
                        "error_message": None
                    }
            else:
                # Create default filter entry if no filters found
                f_json = {
                    "Category": "filter",
                    "filter_input_column": "no_filter",
                    "Description": "No specific filter applied",
                    "filter_logic": "No filtering"
                }
                
                combination_data = {
                    "plot_id": plot_id,
                    "y-axis": y_json,
                    "x-axis": x_json,
                    "filter": f_json
                }
                
                yield {
                    "combination_index": combination_index,
                    "combination_data": combination_data,
                    "has_error": False,
                    "error_message": None
                }
        else:
            # Yield error for incomplete combinations
            combination_index += 1
            yield {
                "combination_index": combination_index,
                "combination_data": None,
                "has_error": True,
                "error_message": f"Incomplete combination for {plot_id}: missing y-axis or x-axis data"
            }

def process_single_combination_alpha3(alpha2_output: dict, plot_index: int) -> dict:
    """
    Process a single combination from alpha2 output for parallel processing.
    Uses the same logic as iterate_alpha3_processing but for a specific plot.
    
    Args:
        alpha2_output (dict): Alpha2 output containing the specific combination
        plot_index (int): Index of the plot being processed (1-based)
        
    Returns:
        dict: Formatted output for this specific combination with same structure as iterator
    """
    try:
        specific_plot_id = f"Plot_{plot_index}"
        
        # Use the existing iterator logic for the specific plot
        for result in iterate_alpha3_processing(alpha2_output, specific_plot_id):
            if not result["has_error"]:
                return result["combination_data"]
            else:
                return {"error": result["error_message"]}
        
        # If no result was yielded, the plot doesn't exist
        return {"error": f"Plot {specific_plot_id} not found in alpha2 output"}
        
    except Exception as e:
        return {"error": f"Error processing combination {plot_index}: {str(e)}"}

