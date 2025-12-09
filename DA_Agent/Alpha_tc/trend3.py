import pandas as pd
from typing import Dict, List, Any

def extract_plot_combinations(trend2_output: Dict[str, Any]) -> List[Dict]:
    """
    Extract individual plot combinations from trend2 output.
    Updated to handle the new simplified trend2 output format.
    
    Args:
        trend2_output: Dictionary containing the trend2 metrics output
        
    Returns:
        List of dictionaries, each containing one plot's metrics
    """

    combinations = [{
        "plot_number": "1",
        "metrics": trend2_output
    }]
    
    return combinations

def process_single_combination(plot_data: Dict) -> pd.DataFrame:
    """
    Process a single plot combination and convert to DataFrame.
    Updated to handle the new trend2 output format including filters and classification.
    
    Args:
        plot_data: Dictionary containing one plot's metrics
        
    Returns:
        pandas DataFrame with the restructured trend metrics including filters and classification
    """
    
    plot_number = plot_data["plot_number"]
    metrics = plot_data["metrics"]
    
    
    
    # Extract X-axis information - updated for new format
    x_axis = {
        "metric": "",
        "input_feature": "",
        "agg_logic": ""
    }
    
    # Look for Plot_1_X-axis (time) format first, then fallback to X-axis (time)
    x_axis_key = f"Plot_{plot_number}_X-axis (time)"
    if x_axis_key not in metrics:
        x_axis_key = "X-axis (time)"
    
    if x_axis_key in metrics:
        x_data = metrics[x_axis_key]
        x_axis["metric"] = x_data.get("x_metric", "")
        x_axis["input_feature"] = x_data.get("Mapped Feature", "")
        x_axis["agg_logic"] = x_data.get("Aggregation / Filtering / Extraction logic", "")
    
    # Extract Segmentation information - updated for new format
    segmentation = {
        "metric": "",
        "input_feature": "",
        "agg_logic": ""
    }
    
    seg_key = f"Plot_{plot_number}_Segmentation/Legend"
    if seg_key not in metrics:
        seg_key = "Segmentation/Legend"
    
    if seg_key in metrics:
        seg_data = metrics[seg_key]
        segmentation["metric"] = seg_data.get("segmentation_metric", "")
        segmentation["input_feature"] = seg_data.get("Mapped Feature", "")
        segmentation["agg_logic"] = seg_data.get("Aggregation / Filtering / Extraction logic", "")
    
    # Extract Y-axis information - updated for new format
    y_axis_entries = []
    
    # Try multiple possible Y-axis key formats
    possible_y_keys = [
        f"Plot_{plot_number}_Y-axis",
        "Y-axis",
        f"Plot_{plot_number}_Y-axis 1 (action)",
        "Y-axis 1 (action)",
        f"Plot_{plot_number}_Y-axis 2 (optional)",
        "Y-axis 2 (optional)",
        f"Plot_{plot_number}_Y-axis 3 (outcome)",
        "Y-axis 3 (outcome)"
    ]
    
    for y_axis_key in possible_y_keys:
        if y_axis_key in metrics:
            y_data = metrics[y_axis_key]
            y_axis_entries.append({
                "metric": y_data.get("y_metric", ""),
                "input_feature": y_data.get("Mapped Feature", ""),
                "agg_logic": y_data.get("Aggregation / Filtering / Extraction logic", "")
            })
    
    # Extract Filter information - updated for new format (filter1, filter2, etc.)
    filters = []
    filter_count = 1
    while True:
        filter_key = f"Plot_{plot_number}_filter{filter_count}"
        if filter_key not in metrics:
            filter_key = f"filter{filter_count}"
        
        if filter_key in metrics:
            filter_data = metrics[filter_key]
            filters.append({
                "filter_number": filter_count,
                "filter_metric": filter_data.get("filter_metric", ""),
                "input_feature": filter_data.get("Mapped Feature", ""),
                "agg_logic": filter_data.get("Aggregation / Filtering / Extraction Logic", "")
            })
            filter_count += 1
        else:
            break
    
    # Build DataFrame rows
    rows = []
    for i, y in enumerate(y_axis_entries, 1):
        row = {
            "Plot_Number": f"Plot_{plot_number}",
            "Y-axis_Number": f"Y-axis_{i}",
            "Y-axis Metric": y["metric"],
            "Y-axis Input Column": y["input_feature"],
            "Y-axis Aggregation Logic": y["agg_logic"],
            
            "X-axis Metric": x_axis["metric"],
            "X-axis Input Column": x_axis["input_feature"],
            "X-axis Aggregation Logic": x_axis["agg_logic"],
            
            "Segmentation Metric": segmentation["metric"],
            "Segmentation Input Column": segmentation["input_feature"],
            "Segmentation Logic": segmentation["agg_logic"]
        }
        
        # Add filter information to the row
        for j, filter_info in enumerate(filters, 1):
            row[f"Filter_{j}_Metric"] = filter_info["filter_metric"]
            row[f"Filter_{j}_Input_Column"] = filter_info["input_feature"]
            row[f"Filter_{j}_Logic"] = filter_info["agg_logic"]
        
        rows.append(row)
    
    
    
    df = pd.DataFrame(rows)
    
    
    return df

