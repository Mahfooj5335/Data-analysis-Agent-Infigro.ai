import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # its for  Non-interactive backend for thread safety
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List
from datetime import datetime

# Import required functions
import sys
sys.path.append('c:\\Users\\Mahfooj ali\\OneDrive\\Desktop\\DA_Agent\\Alpha_t2')
sys.path.append('c:\\Users\\Mahfooj ali\\OneDrive\\Desktop\\DA_Agent')

from sqltool_query_gen import get_trendline_sql_query_from_agent
from Postgre_data_retriev import get_data



def generate_smooth_trendline_plot(df: pd.DataFrame, combination_key: str, combination_index: int) -> str:
    """
    Generate smooth trendline plot from DataFrame with fixed column structure.
    
    Expected DataFrame structure (columns are always in this order):
    - Column 1: segment_label (high, low, medium) - FIXED
    - Column 2: segment_type (win_ratio, etc.) - FIXED  
    - Column 3: X-axis variable (days_since_last_deposit, etc.) - CHANGES per combination
    - Column 4: Y-axis metric (avg_daily_gameplay_volume, etc.) - CHANGES per combination
    
    Args:
        df: DataFrame with data for plotting
        combination_key: Name of the combination
        combination_index: Index for naming
        
    Returns:
        Path to saved plot file
    """
    print(f"🔄 Creating smooth trendline plot for: {combination_key}")
    
    try:
        # Create output directory
        os.makedirs("trendline_plots", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_filename = f"trendline_plots/trendline_{combination_index}_{timestamp}.png"
        
        # Get column names and validate structure
        columns = list(df.columns)
        print(f"📊 DataFrame columns: {columns}")
        print(f"📊 DataFrame shape: {df.shape}")
        print(f"📊 Data preview:")
        print(df.head().to_string())
        
        if len(columns) >= 4:
            # FIXED structure: segment_label, segment_type, x_variable, y_metric
            segment_label_col = "segment_label"  
            segment_type_col = "segment_type"    
            x_col = columns[2]                   
            y_col = columns[3]                  
            
            print(f"📊 Using FIXED structure:")
            print(f"   Segment Column: {segment_label_col}")
            print(f"   Segment Type: {segment_type_col}")
            print(f"   X-axis (Variable): {x_col}")
            print(f"   Y-axis (Metric): {y_col}")
            
            # Set style for clean plots
            plt.style.use('default')
            sns.set_theme(style="whitegrid")
            fig, ax = plt.subplots(figsize=(14, 8))
            
            # Get unique segments and create color mapping, filtering out None values
            unique_segments_raw = df[segment_label_col].unique()
            # Filter out None values and convert to list for sorting
            unique_segments = sorted([seg for seg in unique_segments_raw if seg is not None])
            colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#592E83']  
            color_map = {segment: colors[i % len(colors)] for i, segment in enumerate(unique_segments)}
            
            print(f"📊 Found segments: {unique_segments}")
            if any(seg is None for seg in unique_segments_raw):
                none_count = sum(1 for seg in unique_segments_raw if seg is None)
                print(f"⚠️ Warning: Found {none_count} None values in segment labels, these will be excluded from plotting")
            
            for segment in unique_segments:
                segment_data = df[df[segment_label_col] == segment].copy()
                
                if len(segment_data) == 0:
                    print(f"⚠️ No data for segment: {segment}")
                    continue
                
                # Sort by X-axis for proper line connections
                segment_data = segment_data.sort_values(x_col).reset_index(drop=True)
                print(f"📊 Segment '{segment}' has {len(segment_data)} data points")
                
                # Apply smoothing using rolling average for smooth curves
                if len(segment_data) > 1:
                    window_size = max(1, min(3, len(segment_data) // 2))
                    y_smooth = segment_data[y_col].rolling(window=window_size, min_periods=1, center=True).mean()
                else:
                    y_smooth = segment_data[y_col]
                
                # Plot smooth trendline
                ax.plot(segment_data[x_col], y_smooth, 
                       label=segment.title(), 
                       color=color_map[segment],
                       linewidth=3, 
                       alpha=0.8,
                       marker='o',
                       markersize=6,
                       markerfacecolor=color_map[segment],
                       markeredgecolor='white',
                       markeredgewidth=1)
            
            # Get segment_type for title
            segment_type = df[segment_type_col].iloc[0] if not df.empty else "Unknown"
            
            # Customize plot appearance
            ax.set_xlabel(x_col.replace('_', ' ').title(), fontsize=14, fontweight='bold')
            ax.set_ylabel(y_col.replace('_', ' ').title(), fontsize=14, fontweight='bold')
            
            # Create descriptive title
            title = f"Trend Lines by Segment for {y_col.replace('_', ' ').title()}"
            ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
            
            # Customize legend
            legend = ax.legend(title=f"Segment Type: {segment_type.replace('_', ' ').title()}", 
                             loc='best', 
                             fontsize=12,
                             title_fontsize=13,
                             frameon=True,
                             fancybox=True,
                             shadow=True)
            
            # Grid styling
            ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.8)
            ax.set_axisbelow(True)
            
            # Remove top and right spines for cleaner look
            sns.despine(top=True, right=True)
            
            # Adjust layout
            plt.tight_layout()
            
            # Save plot with high quality
            plt.savefig(plot_filename, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            print(f"✅ Smooth trendline plot saved successfully: {plot_filename}")
            return plot_filename
            
        elif len(columns) >= 3:
            # Fallback for 3 columns (in case segment_type is missing)
            print(f"⚠️ Using fallback mode for {len(columns)} columns")
            
            # Assume: segment_label, x_variable, y_metric
            segment_col = columns[0]  # segment_label
            x_col = columns[1]        # x_variable  
            y_col = columns[2]        # y_metric
            
            plt.style.use('default')
            sns.set_theme(style="whitegrid")
            fig, ax = plt.subplots(figsize=(14, 8))
            
            # Get unique segments
            unique_segments = sorted(df[segment_col].unique())
            colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#592E83']
            color_map = {segment: colors[i % len(colors)] for i, segment in enumerate(unique_segments)}
            
            # Create plot for each segment with smoothing
            for segment in unique_segments:
                segment_data = df[df[segment_col] == segment].copy()
                segment_data = segment_data.sort_values(x_col).reset_index(drop=True)
                
                if len(segment_data) > 1:
                    window_size = max(1, min(3, len(segment_data) // 2))
                    y_smooth = segment_data[y_col].rolling(window=window_size, min_periods=1, center=True).mean()
                else:
                    y_smooth = segment_data[y_col]
                
                ax.plot(segment_data[x_col], y_smooth, 
                       label=segment.title(), 
                       color=color_map[segment],
                       linewidth=3, 
                       alpha=0.8,
                       marker='o',
                       markersize=6)
            
            ax.set_xlabel(x_col.replace('_', ' ').title(), fontsize=14, fontweight='bold')
            ax.set_ylabel(y_col.replace('_', ' ').title(), fontsize=14, fontweight='bold')
            ax.set_title(f"Trend Lines: {combination_key}", fontsize=16, fontweight='bold', pad=20)
            
            ax.legend(title="Segments", loc='best', fontsize=12, title_fontsize=13)
            ax.grid(True, alpha=0.3)
            sns.despine(top=True, right=True)
            plt.tight_layout()
            
            plt.savefig(plot_filename, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            print(f"✅ Fallback plot saved successfully: {plot_filename}")
            return plot_filename
            
        else:
            print(f"❌ Insufficient columns for plotting: {len(columns)}. Need at least 3 columns.")
            print(f"   Available columns: {columns}")
            plt.close()
            return None
        
    except Exception as e:
        plt.close()
        print(f"❌ Error generating plot for {combination_key}: {e}")
        import traceback
        traceback.print_exc()
        return None


def process_single_trendline_combination(combination_key: str, sql_steps: str, combination_index: int) -> Dict[str, Any]:
    """
    Process a single trendline combination: generate SQL, fetch data, and create plot.
    
    Args:
        combination_key: Name of the combination
        sql_steps: SQL steps from trend4
        combination_index: Index for naming
        
    Returns:
        Dictionary with results for the combination
    """
    print(f"\n🔄 Processing Combination {combination_index}: {combination_key}")
    
    try:
        # Step 1: Generate SQL query
        print(f"📝 Step 1: Generating SQL query...")
        steps_dict = {combination_key: sql_steps}
        sql_result = get_trendline_sql_query_from_agent(steps_dict)
        
        if not sql_result or not sql_result.query:
            return {
                "combination_index": combination_index,
                "combination_key": combination_key,
                "sql_query": None,
                "dataframe": None,
                "plot_path": None,
                "has_error": True,
                "error": "Failed to generate SQL query"
            }
        
        sql_query = sql_result.query
        print(f"✅ SQL query generated successfully")
        print(f"📋 Generated Query (first 200 chars):")
        print(f"```sql\n{sql_query[:200]}...\n```")
        
        # Step 2: Retrieve data
        print(f"📊 Step 2: Retrieving data...")
        df = get_data(sql_query)
        
        if df is None or df.empty:
            return {
                "combination_index": combination_index,
                "combination_key": combination_key,
                "sql_query": sql_query,
                "dataframe": None,
                "plot_path": None,
                "has_error": True,
                "error": "SQL query returned no data"
            }
        
        print(f"✅ Data retrieved successfully. Shape: {df.shape}")
        print(f"📋 Data Preview:")
        print(df.head().to_string())
        
        # Step 3: Generate plot
        print(f"📈 Step 3: Generating plot...")
        plot_path = generate_smooth_trendline_plot(df, combination_key, combination_index)
        
        if not plot_path:
            return {
                "combination_index": combination_index,
                "combination_key": combination_key,
                "sql_query": sql_query,
                "dataframe": df,
                "plot_path": None,
                "has_error": True,
                "error": "Failed to generate plot"
            }
        
        # Success
        return {
            "combination_index": combination_index,
            "combination_key": combination_key,
            "sql_query": sql_query,
            "dataframe": df,
            "plot_path": plot_path,
            "has_error": False
        }
        
    except Exception as e:
        return {
            "combination_index": combination_index,
            "combination_key": combination_key,
            "sql_query": None,
            "dataframe": None,
            "plot_path": None,
            "has_error": True,
            "error": str(e)
        }
