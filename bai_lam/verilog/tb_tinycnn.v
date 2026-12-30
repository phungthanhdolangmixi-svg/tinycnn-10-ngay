// NGAY 9-10 - He thong: 2000 mau test, so tung tang voi golden, dem chu ky, ghi hw_out.txt
`timescale 1ns/1ps
module tb_tinycnn;
  localparam N = 2000;
  reg clk = 0, rst = 1, x_we = 0, start = 0;
  reg [2:0] x_waddr = 0;  reg signed [7:0] x_wdata = 0;
  wire done;  wire [1:0] lop;
  always #5 clk = ~clk;

  tinycnn dut (.clk(clk), .rst(rst), .x_we(x_we), .x_waddr(x_waddr), .x_wdata(x_wdata),
               .start(start), .done(done), .lop(lop));

  reg signed [7:0]  x [0:N*8-1], g_a1 [0:N*3-1], g_a2 [0:N*6-1], g_lop [0:N-1], y [0:N-1];
  reg signed [31:0] g_z [0:N*4-1];
  integer n, t, f, ck, dung, loi1, loi2, loi3, loi4, d1, d2, d3;

  always @(negedge clk) if (!rst) begin           // nghe len ket qua tung tang
    if (dut.vp) begin if (dut.q1 !== g_a1[d1]) loi1 = loi1 + 1; d1 = d1 + 1; end
    if (dut.v2) begin if (dut.q2 !== g_a2[d2]) loi2 = loi2 + 1; d2 = d2 + 1; end
    if (dut.v3) begin if (dut.d3 !== g_z[d3])  loi3 = loi3 + 1; d3 = d3 + 1; end
  end

  initial begin
    $readmemh("hex/x_test.hex", x);  $readmemh("hex/y_test.hex", y);
    $readmemh("hex/g_a1.hex", g_a1); $readmemh("hex/g_a2.hex", g_a2);
    $readmemh("hex/g_z.hex", g_z);   $readmemh("hex/g_lop.hex", g_lop);
    f = $fopen("hw_out.txt", "w");
    dung = 0; loi1 = 0; loi2 = 0; loi3 = 0; loi4 = 0; d1 = 0; d2 = 0; d3 = 0;
    repeat (2) @(negedge clk);
    rst = 0;
    for (n = 0; n < N; n = n + 1) begin
      x_we = 1;
      for (t = 0; t < 8; t = t + 1) begin x_waddr = t; x_wdata = x[n*8 + t]; @(negedge clk); end
      x_we = 0;
      start = 1; ck = 0;
      while (!done && ck < 500) begin @(negedge clk); start = 0; ck = ck + 1; end
      if (lop !== g_lop[n]) loi4 = loi4 + 1;
      if (lop === y[n]) dung = dung + 1;
      $fdisplay(f, "%0d %0d", lop, ck);
      if (n < 3) $display("mau %0d: lop = %0d  nhan = %0d  %0d chu ky", n, lop, y[n], ck);
      @(negedge clk);
    end
    $fclose(f);
    $display("tang 1: %0d gia tri, %0d lech", d1, loi1);
    $display("tang 2: %0d gia tri, %0d lech", d2, loi2);
    $display("FC    : %0d gia tri, %0d lech", d3, loi3);
    $display("lop   : %0d mau, %0d lech golden, %0d dung nhan (%0d.%0d%0d%%)",
             N, loi4, dung, dung*100/N, (dung*1000/N)%10, (dung*10000/N)%10);
    if (loi1+loi2+loi3+loi4 == 0 && d1 == N*3 && d2 == N*6 && d3 == N*4) $display("PASS");
    else $display("FAIL");
    $stop;
  end
endmodule
