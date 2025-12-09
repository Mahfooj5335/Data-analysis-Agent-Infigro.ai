# Unified Parallel Pipeline for Gaming Analytics
# Production-ready main script that runs both Alpha (Comparison) and Trend chains in parallel
# Optimized for maximum performance and minimal execution time

import json
import sys
import os
import time
from typing import Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

# Fix matplotlib backend for thread safety before any plotting imports
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend to prevent Tkinter threading issues

# Add the parent directory to the path to import from chains
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import alpha chain components
from alpha1 import run_alpha1_chain
from parallel_processor import process_combinations_parallel, get_successful_results
from sqltool_query_gen import get_sql_query_from_agent
from Postgre_data_retriev import get_data

# Import trend chain components
from trend1 import run_trendline_chain1
from parallel_trend_processor import process_trend_combinations_parallel, get_successful_trend_results


def run_alpha_pipeline(user_insight: str, max_workers: int = 4) -> Dict[str, Any]:
    """
    Execute the complete alpha (comparison) pipeline.
    
    Args:
        user_insight: The user insight to analyze
        max_workers: Maximum number of parallel workers
        
    Returns:
        Dict containing alpha pipeline results
    """
    print(f"\n🔍 Starting Alpha (Comparison) Pipeline...")
    start_time = time.time()
    
    try:
        # Step 1: Run Alpha1 Chain
        print("🔄 Running Alpha1 Chain...")
        alpha1_output = run_alpha1_chain(user_insight)
        
        if "error" in alpha1_output:
            return {
                "status": "error",
                "error": f"Alpha1 failed: {alpha1_output['error']}",
                "pipeline": "alpha"
            }
        
        print(f"✅ Alpha1 completed. Found {len(alpha1_output.get('Bar_chart_plot', []))} combinations")
        
        # Step 2: Process all combinations in parallel
        total_combinations = len(alpha1_output.get('Bar_chart_plot', []))
        if total_combinations == 0:
            return {
                "status": "error",
                "error": "No combinations found in alpha1 output",
                "pipeline": "alpha"
            }
        
        print(f"🚀 Processing {total_combinations} combinations in parallel (max_workers: {max_workers})...")
        
        parallel_results = process_combinations_parallel(
            alpha1_output=alpha1_output,
            sql_query_gen_func=get_sql_query_from_agent,
            data_retriev_func=get_data,
            max_workers=max_workers
        )
        
        # Organize results
        organized_results = get_successful_results(parallel_results)
        
        # Add metadata
        organized_results["pipeline"] = "alpha"
        organized_results["alpha1_output"] = alpha1_output
        organized_results["total_combinations"] = total_combinations
        organized_results["processing_time"] = time.time() - start_time
        organized_results["status"] = "success"
        
        print(f"✅ Alpha Pipeline completed in {organized_results['processing_time']:.2f}s")
        return organized_results
        
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "pipeline": "alpha",
            "processing_time": time.time() - start_time
        }


def run_trend_pipeline(user_insight: str, max_workers: int = 4) -> Dict[str, Any]:
    """
    Execute the complete trend (trendline) pipeline.
    
    Args:
        user_insight: The user insight to analyze
        max_workers: Maximum number of parallel workers
        
    Returns:
        Dict containing trend pipeline results
    """
    print(f"\n📈 Starting Trend (Trendline) Pipeline...")
    start_time = time.time()
    
    try:
        # Step 1: Run Trend1 Chain
        print("🔄 Running Trend1 Chain...")
        trend1_output = run_trendline_chain1(user_insight)
        
        if not trend1_output or "error" in str(trend1_output):
            return {
                "status": "error",
                "error": f"Trend1 failed: {trend1_output}",
                "pipeline": "trend"
            }
        
        # Extract combinations
        trendline_plots = trend1_output.get("trendline_plot", [])
        total_combinations = len(trendline_plots)
        
        if total_combinations == 0:
            return {
                "status": "error",
                "error": "No combinations found in trend1 output",
                "pipeline": "trend"
            }
        
        print(f"✅ Trend1 completed. Found {total_combinations} combinations")
        print(f"🚀 Processing {total_combinations} combinations in parallel (max_workers: {max_workers})...")
        
        # Step 2: Process all combinations in parallel
        parallel_results = process_trend_combinations_parallel(
            trend1_output=trend1_output,
            max_workers=max_workers
        )
        
        # Organize results
        organized_results = get_successful_trend_results(parallel_results)
        
        # Add metadata
        organized_results["pipeline"] = "trend"
        organized_results["trend1_output"] = trend1_output
        organized_results["total_combinations"] = total_combinations
        organized_results["processing_time"] = time.time() - start_time
        organized_results["status"] = "success"
        
        print(f"✅ Trend Pipeline completed in {organized_results['processing_time']:.2f}s")
        return organized_results
        
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "pipeline": "trend",
            "processing_time": time.time() - start_time
        }


def run_unified_parallel_analysis(user_insight: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Run both alpha and trend pipelines in parallel for maximum efficiency.
    
    Args:
        user_insight: The user insight to analyze
        
    Returns:
        Tuple of (alpha_results, trend_results)
    """
    print(f"🚀 UNIFIED PARALLEL ANALYSIS STARTING")
    print(f"📝 Analyzing Insight: {user_insight}")
    print("=" * 80)
    
    overall_start_time = time.time()
    
    # Calculate optimal max_workers based on system capabilities
    # For production, consider database connection limits and API rate limits
    max_workers_per_pipeline = min(4, os.cpu_count() or 4)
    
    # Run both pipelines concurrently using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as executor:
        print(f"🔥 Starting both pipelines concurrently...")
        print(f"⚙️  Max workers per pipeline: {max_workers_per_pipeline}")
        
        # Submit both pipeline tasks
        alpha_future = executor.submit(run_alpha_pipeline, user_insight, max_workers_per_pipeline)
        trend_future = executor.submit(run_trend_pipeline, user_insight, max_workers_per_pipeline)
        
        # Wait for both to complete and collect results
        print(f"⏳ Waiting for both pipelines to complete...")
        
        # Get results as they complete
        alpha_results = alpha_future.result()
        trend_results = trend_future.result()
    
    total_time = time.time() - overall_start_time
    
    # Print comprehensive summary
    print("\n" + "=" * 80)
    print(f"🎉 UNIFIED ANALYSIS COMPLETED in {total_time:.2f}s")
    print("=" * 80)
    
    # Alpha Results Summary
    alpha_status = alpha_results.get("status", "unknown")
    print(f"\n🔍 ALPHA (COMPARISON) RESULTS:")
    if alpha_status == "success":
        alpha_summary = alpha_results.get("processing_summary", {})
        print(f"  ✅ Status: SUCCESS")
        print(f"  ⏱️  Time: {alpha_results.get('processing_time', 0):.2f}s")
        print(f"  📊 Combinations: {alpha_summary.get('successful_combinations', 0)}/{alpha_summary.get('total_combinations', 0)}")
        
        # New segmentation pipeline summary
        plot_classifications = alpha_results.get("plot_classifications", {})
        segmentation_ranges = alpha_results.get("segmentation_ranges", {})
        print(f"  🎯 Plot Classifications: {len(plot_classifications)}")
        print(f"  📐 Dynamic Label Ranges: {len(segmentation_ranges)}")
        
        # Alpha plots summary
        alpha5_results = alpha_results.get("alpha5_results", {})
        successful_plots = sum(1 for r in alpha5_results.values() if r.get('status') == 'success')
        print(f"  📈 Generated Plots: {successful_plots}/{len(alpha5_results)}")
    else:
        print(f"  ❌ Status: FAILED")
        print(f"  💥 Error: {alpha_results.get('error', 'Unknown error')}")
    
    # Trend Results Summary
    trend_status = trend_results.get("status", "unknown")
    print(f"\n📈 TREND (TRENDLINE) RESULTS:")
    if trend_status == "success":
        trend_summary = trend_results.get("processing_summary", {})
        print(f"  ✅ Status: SUCCESS")
        print(f"  ⏱️  Time: {trend_results.get('processing_time', 0):.2f}s")
        print(f"  📊 Combinations: {trend_summary.get('successful_combinations', 0)}/{trend_summary.get('total_combinations', 0)}")
        
        # Trend plots summary
        trend5_results = trend_results.get("trend5_results", {})
        successful_plots = sum(1 for r in trend5_results.values() if r.get('plot_path'))
        print(f"  🎯 Generated Plots: {successful_plots}/{len(trend5_results)}")
        
        # Insights summary
        trend6_insights = trend_results.get("trend6_insights", {})
        successful_insights = sum(1 for i in trend6_insights.values() if i)
        print(f"  🧠 Generated Insights: {successful_insights}/{len(trend6_insights)}")
    else:
        print(f"  ❌ Status: FAILED")
        print(f"  💥 Error: {trend_results.get('error', 'Unknown error')}")
    
    # Performance metrics
    print(f"\n⚡ PERFORMANCE METRICS:")
    print(f"  🕐 Total Execution Time: {total_time:.2f}s")
    
    if alpha_status == "success" and trend_status == "success":
        sequential_time = alpha_results.get('processing_time', 0) + trend_results.get('processing_time', 0)
        speedup = sequential_time / total_time if total_time > 0 else 0
        print(f"  📈 Estimated Sequential Time: {sequential_time:.2f}s")
        print(f"  🚀 Parallel Speedup: {speedup:.2f}x")
        
        total_combinations = (alpha_results.get('total_combinations', 0) + 
                            trend_results.get('total_combinations', 0))
        throughput = total_combinations / total_time if total_time > 0 else 0
        print(f"  📊 Processing Throughput: {throughput:.2f} combinations/second")
    
    return alpha_results, trend_results


def save_unified_results(alpha_results: Dict[str, Any], trend_results: Dict[str, Any], 
                        user_insight: str) -> str:
    """
    Save unified results to a JSON file.
    
    Args:
        alpha_results: Alpha pipeline results
        trend_results: Trend pipeline results
        user_insight: Original user insight
        
    Returns:
        str: Path to the saved file
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    insight_slug = user_insight[:30].replace(' ', '_').replace(',', '').replace('.', '')
    output_file = f"unified_analysis_results_{insight_slug}_{timestamp}.json"
    
    unified_results = {
        "timestamp": timestamp,
        "user_insight": user_insight,
        "alpha_results": alpha_results,
        "trend_results": trend_results,
        "summary": {
            "alpha_status": alpha_results.get("status"),
            "trend_status": trend_results.get("status"),
            "total_alpha_combinations": alpha_results.get("total_combinations", 0),
            "total_trend_combinations": trend_results.get("total_combinations", 0),
            "alpha_processing_time": alpha_results.get("processing_time", 0),
            "trend_processing_time": trend_results.get("processing_time", 0)
        }
    }
    
    try:
        # Convert any non-serializable objects to strings for JSON output
        serializable_results = json.loads(json.dumps(unified_results, default=str))
        with open(output_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        print(f"\n💾 Unified results saved to: {output_file}")
        return output_file
    except Exception as e:
        print(f"⚠️ Could not save unified results to file: {str(e)}")
        return ""


def main():
    """
    Main function for unified parallel analysis with new segmentation pipeline.
    Production-ready implementation with optimized performance and dynamic label ranges.
    
    NEW SEGMENTATION PIPELINE:
    1. alpha_plot_classif.py → classification for each combination  
    2. Segmentation_steps.py → dynamic prompts based on classification
    3. Segmentation_sql_generator.py → SQL generation
    4. Segmentation_data_retriver.py → data retrieval 
    5. Segmentation_range_inference.py → dynamic label ranges
    6. alpha2 → alpha3 → alpha4 (with dynamic label ranges) → alpha5 → alpha6
    """
    # User insight to analyze
    user_insight = (
        "  Deposits made before gameplay often lead to increased session lengths but can also lead to higher churn if losses occur.")
    
    print(f"🎮 GAMING ANALYTICS - UNIFIED PARALLEL PROCESSING")
    print(f"🏭 Production Mode: Maximum Performance & Efficiency")
    print(f"🆕 NEW: Dynamic Segmentation Pipeline with Label Range Inference")
    print(f"📅 Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    # Run unified analysis
    alpha_results, trend_results = run_unified_parallel_analysis(user_insight)
    
    # Save results
    save_unified_results(alpha_results, trend_results, user_insight)
    
    # Final summary
    both_successful = (alpha_results.get("status") == "success" and 
                      trend_results.get("status") == "success")
    
    if both_successful:
        print(f"\n🏆 MISSION ACCOMPLISHED!")
        print(f"  ✅ Both Alpha and Trend pipelines completed successfully")
        print(f"  🆕 Dynamic segmentation pipeline executed successfully")
        print(f"  📊 Check 'Alpha_plots' folder for comparison plots")
        print(f"  📈 Check 'trendline_plots' folder for trend plots")
        print(f"  🧠 AI insights generated for trend analysis")
        print(f"  🎯 Dynamic label ranges generated for each combination")
    else:
        print(f"\n⚠️  PARTIAL SUCCESS:")
        if alpha_results.get("status") == "success":
            print(f"  ✅ Alpha pipeline: SUCCESS")
        else:
            print(f"  ❌ Alpha pipeline: FAILED")
        
        if trend_results.get("status") == "success":
            print(f"  ✅ Trend pipeline: SUCCESS")
        else:
            print(f"  ❌ Trend pipeline: FAILED")
    
    print("=" * 80)
    return alpha_results, trend_results


if __name__ == "__main__":
    results = main()
