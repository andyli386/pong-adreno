// SPDX-License-Identifier: MIT
#pragma once
#include <pexpert/pexpert.h>
#include <libkern/libkern.h>

/* Thor keeps the real CP and its acknowledged parent power votes in the
 * kernel when software composition is selected. Never publish a GPU endpoint
 * for an application or the render server in that mode. */
static inline int pongThorSoftwareDisplay(void)
{
    char board[16] = {0};
    unsigned software = 0;
    return PE_parse_boot_argn("arp0", board, sizeof(board)) &&
        strncmp(board, "thor", sizeof(board)) == 0 &&
        PE_parse_boot_argn("pong_ui_software", &software, sizeof(software)) && software == 1;
}
