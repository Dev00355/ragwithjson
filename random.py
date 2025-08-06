jq_schema='.[] | select(length > 0) | to_entries | map("\(.key): \(.value|tostring)") | join(", ")',
