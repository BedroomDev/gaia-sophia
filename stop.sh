#!/usr/bin/env bash
# Stop Gaia Sophia
pkill -f gaia-server && echo "Gaia stopped." || echo "Gaia was not running."
