import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List
from datetime import datetime


def generate_plot_from_dataframe(df: pd.DataFrame, plan_name: str, sql_query: str) -> Dict[str, Any]:
    """
    Generates a bar plot from a DataFrame with a fixed column structure.
    """
    print(f"🔄 Creating plot from data for: {plan_name}")
    
    # 🎯 VALIDATION: Check for data explosion issue
    if len(df) > 20:
        print(f"⚠️ WARNING: DataFrame has {len(df)} rows instead of expected ~5 rows")
        print(f"This indicates potential segment_type assignment issue.")
        print(f"First few segment_type values: {df['segment_type'].unique()[:10] if 'segment_type' in df.columns else 'N/A'}")
    
    # Define plot file path
    os.makedirs("Alpha_plots", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_filename = f"Alpha_plots/bar_chart_{timestamp}.png"
    
    try:
        # Set style
        plt.style.use('default')
        sns.set_theme(style="whitegrid")
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Identify metric column
        metric_col = [col for col in df.columns if col not in ['segment_label', 'segment_type']][0]
        
        # Clean data: handle missing values
        print(f"🔍 Checking data for missing values...")
        print(f"Data shape: {df.shape}")
        print(f"Missing values in {metric_col}: {df[metric_col].isna().sum()}")
        
        # Fill missing values with 0 or remove rows with missing values
        if df[metric_col].isna().any():
            print(f"⚠️ Found missing values in {metric_col}, filling with 0")
            df[metric_col] = df[metric_col].fillna(0)
        
        # Convert to numeric if needed
        df[metric_col] = pd.to_numeric(df[metric_col], errors='coerce')
        
        # Sort dataframe for consistency
        df = df.sort_values('segment_label', ascending=False)
        
        # Create bar plot
        bars = sns.barplot(
            x='segment_label',
            y=metric_col,
            data=df,
            ax=ax,
            hue='segment_label',
            dodge=False,
            legend=False
        )
        
        # Add value labels
        for bar in bars.patches:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                height,
                f'{height:.2f}',
                ha='center',
                va='bottom',
                fontsize=10,
                fontweight='bold'
            )
        
        # Title
        ax.set_title(
            f"Comparison plot for {metric_col.replace('_', ' ').title()} by Segment",
            fontsize=16,
            fontweight='bold',
            pad=20
        )
        
        # Axis labels
        ax.set_xlabel("Segment Label", fontsize=12, fontweight='bold')
        ax.set_ylabel(metric_col.replace('_', ' ').title(), fontsize=12, fontweight='bold')
        
        # --- Custom Legend ---
        legend_labels = [
            f"{seg} ({df.loc[df['segment_label']==seg, metric_col].values[0]:.2f})"
            for seg in df['segment_label']
        ]
        
        # Map bar colors to segment labels
        color_mapping = {
            seg: bar.get_facecolor()
            for seg, bar in zip(df['segment_label'], bars.patches)
        }
        
        custom_handles = [
            plt.Rectangle((0,0),1,1, facecolor=color_mapping[seg]) for seg in df['segment_label']
        ]
        
        # Dynamic legend placement
        ax.legend(
            custom_handles,
            legend_labels,
            title=f"Segment Type: {str(df['segment_type'].iloc[0]).replace('_',' ').title()}",
            loc='best',   # 👈 chooses best empty spot dynamically
            fontsize=10,
            title_fontsize=11
        )
        
        # Clean look
        sns.despine(top=True, right=True)
        plt.tight_layout()
        
        # Save figure
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Plot saved successfully: {plot_filename}")
        
        return {
            'status': 'success',
            'plot_filename': plot_filename,
            'data_shape': df.shape,
            'sql_query': sql_query
        }
    
    except Exception as e:
        plt.close()
        print(f"❌ Plot generation failed for {plan_name}: {e}")
        return {
            'status': 'error',
            'message': f"Plot generation failed: {str(e)}",
            'plan_name': plan_name
        }