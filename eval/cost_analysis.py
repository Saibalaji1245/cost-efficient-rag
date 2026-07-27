def estimate_monthly_cost(vector_count: int, dim: int = 384) -> dict:
    """Estimate disk/RAM cost for embedded vector DB vs standard managed DB."""
    # Bytes per float32 = 4 bytes
    raw_vector_bytes = vector_count * dim * 4
    metadata_bytes = vector_count * 500  # ~500 bytes per metadata doc
    total_gb = (raw_vector_bytes + metadata_bytes) / (1024 ** 3)

    # EBS/S3 disk storage cost ($0.08 per GB per month)
    embedded_storage_cost = total_gb * 0.08

    # Managed Vector DB estimation (Base pod cost + scaling tier estimation)
    if vector_count <= 100_000:
        managed_cost = 70.00  # Minimal pod cost
    elif vector_count <= 1_000_000:
        managed_cost = 280.00 # Multiple pods / higher RAM
    else:
        managed_cost = 1200.00 # Multi-node cluster

    return {
        "vector_count": f"{vector_count:,}",
        "storage_size_gb": round(total_gb, 4),
        "embedded_db_cost_usd": round(embedded_storage_cost, 4),
        "managed_db_cost_usd": managed_cost,
        "savings_percentage": round((1 - (embedded_storage_cost / managed_cost)) * 100, 2)
    }

def generate_benchmark_table():
    scales = [100_000, 1_000_000, 10_000_000]
    results = [estimate_monthly_cost(s) for s in scales]
    
    table = "| Vector Scale | Storage (GB) | Embedded Cost (USD) | Managed Cost (USD) | Savings (%) |\n"
    table += "|---|---|---|---|---|\n"
    for r in results:
        table += f"| {r['vector_count']} | {r['storage_size_gb']} | ${r['embedded_db_cost_usd']} | ${r['managed_db_cost_usd']} | {r['savings_percentage']}% |\n"
    
    return table

if __name__ == "__main__":
    print(generate_benchmark_table())
