program read_dir_wan
  implicit none
  integer :: ntk, nwf, nb, nk1, nk2, nk3, na1, na2, na3
  integer :: ik, ib, jb, iw, ig, ng, nt, mxx, id1, id2, id3, ns, ih, jh
  integer, allocatable :: ngi(:), nb_arr(:)
  complex(8), allocatable :: c0(:,:), unt(:,:,:)
  real(8), allocatable :: coord(:,:)
  real(8) :: re, im, trace_sum, norm_k, max_dev, csum
  real(8) :: hsum, h00_re, h00_im
  character(len=256) :: arg
  character(len=99) :: h1, h2, h3

  call get_command_argument(1, arg); read(arg,*) ntk
  call get_command_argument(2, arg); read(arg,*) nwf
  call get_command_argument(3, arg); read(arg,*) nk1
  call get_command_argument(4, arg); read(arg,*) nk2
  call get_command_argument(5, arg); read(arg,*) nk3
  na1 = nk1 / 2; na2 = nk2 / 2; na3 = nk3 / 2

  allocate(ngi(ntk))
  open(77, file='ngi.txt', status='old')
  do ik = 1, ntk
    read(77, *) ngi(ik)
  end do
  close(77)

  ! --- dat.ns-nb (chiqw.F:885 / m_rd_dat_wan.f90:26)
  allocate(nb_arr(ntk))
  open(149, file='dir-wan/dat.ns-nb', status='old')
  do ik = 1, ntk
    read(149, *) ns, nb_arr(ik)
  end do
  close(149)
  mxx = maxval(nb_arr)

  ! --- dat.umat (chiqw.F:898 / m_rd_dat_wan.f90:48)
  open(150, file='dir-wan/dat.umat', status='old')
  read(150, *) nb
  if (nb /= nwf) stop 'umat NWF mismatch'
  allocate(unt(mxx, nwf, ntk)); unt = 0.0d0
  do ik = 1, ntk
    do jb = 1, nb_arr(ik)
      read(150, *)(unt(jb, iw, ik), iw = 1, nwf)
    end do
  end do
  close(150)

  trace_sum = 0.0d0
  do ik = 1, ntk
    do jb = 1, nb_arr(ik)
      do iw = 1, nwf
        trace_sum = trace_sum + abs(unt(jb, iw, ik))**2
      end do
    end do
  end do

  ! --- dat.wan (calc_intW.F:347 / m_rd_dat_wan.f90:63)
  open(113, file='dir-wan/dat.wan', form='unformatted', status='old')
  rewind(113)
  read(113) nt
  if (nt /= nwf) stop 'wan NWF mismatch'
  max_dev = 0.0d0
  do ik = 1, ntk
    ng = ngi(ik)
    allocate(c0(ng, nwf)); c0 = 0.0d0
    read(113)((c0(ig, iw), ig = 1, ng), iw = 1, nwf)
    norm_k = 0.0d0
    do iw = 1, nwf
      do ig = 1, ng
        norm_k = norm_k + abs(c0(ig, iw))**2
      end do
    end do
    max_dev = max(max_dev, abs(norm_k - dble(nwf)))
    deallocate(c0)
  end do
  close(113)

  ! --- dat.wan-center (calc_intW.F:376 / calc_intJ.F:359)
  allocate(coord(3, nwf)); coord = 0.0d0
  open(134, file='dir-wan/dat.wan-center', status='old')
  read(134, '(a)') h1
  read(134, '(a)') h2
  do iw = 1, nwf
    read(134, *) coord(1, iw), coord(2, iw), coord(3, iw)
  end do
  close(134)
  csum = sum(abs(coord))

  ! --- dat.h_mat_r (m_rd_dat_wan.f90:100)
  hsum = 0.0d0
  h00_re = 0.0d0
  h00_im = 0.0d0
  open(122, file='dir-wan/dat.h_mat_r', status='old')
  rewind(122)
  read(122, '(a)') h1
  read(122, '(a)') h2
  read(122, '(a)') h3
  do id1 = -na1, na1
    do id2 = -na2, na2
      do id3 = -na3, na3
        read(122, *) ih, jh, ik
        do ih = 1, nwf
          do jh = 1, nwf
            read(122, '(i5,i5,2f20.10)') ik, ig, re, im
            hsum = hsum + abs(re) + abs(im)
            if (id1 == 0 .and. id2 == 0 .and. id3 == 0 .and. ih == 1 .and. jh == 1) then
              h00_re = re; h00_im = im
            end if
          end do
        end do
        read(122, *)
      end do
    end do
  end do
  close(122)

  write(6, '(a,2i10)') 'nwf ntk=', nwf, ntk
  write(6, '(a,es24.16)') 'trace_sum=', trace_sum
  write(6, '(a,es24.16)') 'wan_norm_maxdev=', max_dev
  write(6, '(a,3es24.16)') 'center_1=', coord(1,1), coord(2,1), coord(3,1)
  write(6, '(a,es24.16)') 'center_csum=', csum
  write(6, '(a,es24.16)') 'hmat_sum=', hsum
  write(6, '(a,2es24.16)') 'hmat00_1_1=', h00_re, h00_im
end program read_dir_wan
