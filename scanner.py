.github/workflows/scan.ymlname: Crypto Signal Scanner

on:
  schedule:
    - cron: "*/15 * * * *"
  workflow_dispatch:
    inputs:
      send_test_notification:
        description: "Send a test ntfy notification even if all coins say WAIT"
        required: false
        default: "false"
        type: choice
        options:
          - "false"
          - "true"

jobs:
  scan:
    runs-on: ubuntu-latest
    steps:
      - name: Check out repository
        uses: actions/checkout@v4

      - name: Restore anti-duplicate & morning summary state
        uses: actions/cache@v4
        with:
                                    2,0-1         T
