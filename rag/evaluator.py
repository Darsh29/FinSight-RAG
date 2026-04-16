from typing import Any, Dict, List

def compute_citation_coverage(result: Dict) -> float:
    """Compute citation coverage percentage."""
    return result.get("metrics", {}).get("coverage_percent", 0.0)

def compute_latency(result: Dict) -> float:
    """Get latency in seconds."""
    return result.get("metrics", {}).get("latency_seconds", 0.0)

def compute_token_estimate(result: Dict) -> Dict[str, int]:
    """Estimate token counts."""
    response = result.get("response", "")
    return {"output_tokens_estimate": len(response) // 4, "response_chars": len(response)}

def compute_metrics(result: Dict) -> Dict[str, Any]:
    """Compute all metrics for a result."""
    if not result.get("success"):
        return {"error": result.get("error", "Unknown error")}
    return {
        "citation_coverage": compute_citation_coverage(result),
        "latency_seconds": compute_latency(result),
        **compute_token_estimate(result),
        "chunks_retrieved": result.get("metrics", {}).get("chunks_retrieved", 0),
        "cited_bullets": result.get("metrics", {}).get("cited_bullets", 0),
        "total_bullets": result.get("metrics", {}).get("total_bullets", 0),
    }

def aggregate_metrics(results: List[Dict]) -> Dict[str, Any]:
    """Aggregate metrics across multiple results."""
    if not results:
        return {}
    successful = [r for r in results if r.get("success")]
    if not successful:
        return {"error": "No successful results"}
    metrics_list = [compute_metrics(r) for r in successful]
    return {
        "count": len(successful),
        "avg_citation_coverage": sum(m["citation_coverage"] for m in metrics_list) / len(metrics_list),
        "avg_latency": sum(m["latency_seconds"] for m in metrics_list) / len(metrics_list),
        "avg_chunks": sum(m["chunks_retrieved"] for m in metrics_list) / len(metrics_list),
        "total_output_tokens": sum(m["output_tokens_estimate"] for m in metrics_list),
    }
