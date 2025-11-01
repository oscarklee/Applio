#!/bin/bash
# Applio - Jetson Orin Nano Edition
# Optimized startup script

# Colors
GREEN='\033[0;32m'
NC='\033[0m'

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Applio - Jetson Orin Nano Edition${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# Load environment
if [ -f ~/.env ]; then
    source ~/.env
elif [ -f .env ]; then
    source .env
else
    echo "⚠️  No .env found, using defaults"
    export APPLIO_HOME=~/dev/applio
    export ORT_TENSORRT_ENGINE_CACHE_ENABLE=1
    export ORT_TENSORRT_CACHE_PATH=~/dev/applio/.cache/trt
    export CUDA_VISIBLE_DEVICES=0
    export TRT_LOGGER_LEVEL=WARNING
fi

# Check if in correct directory
if [ ! -f "app.py" ]; then
    echo "❌ Error: app.py not found"
    echo "   Run this script from ~/dev/applio/"
    exit 1
fi

echo "🚀 Starting Applio..."
echo "   URL: http://localhost:6969"
echo "   Network: http://10.42.0.1:6969"
echo ""

# Start Applio
python app.py --server-name 0.0.0.0 --port 6969

